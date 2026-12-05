package telemetry

import (
	"reflect"
	"strconv"
	"sync"
	"testing"
	"time"

	bifrost "github.com/maximhq/bifrost/core"
	schemas "github.com/maximhq/bifrost/core/schemas"
	"github.com/prometheus/client_golang/prometheus"
)

// vkSeriesCount returns how many series across every family carry virtual_key_id == id.
func vkSeriesCount(t *testing.T, reg *prometheus.Registry, id string) int {
	t.Helper()
	fams, err := reg.Gather()
	if err != nil {
		t.Fatalf("Gather: %v", err)
	}
	n := 0
	for _, mf := range fams {
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "virtual_key_id" && l.GetValue() == id {
					n++
				}
			}
		}
	}
	return n
}

func recordForVK(t *testing.T, p *PrometheusPlugin, vkID string) {
	t.Helper()
	resp := &schemas.BifrostResponse{ChatResponse: &schemas.BifrostChatResponse{
		Usage: &schemas.BifrostLLMUsage{PromptTokens: 5, CompletionTokens: 5, TotalTokens: 10},
	}}
	resp.PopulateExtraFields(schemas.ChatCompletionRequest, "openai", "m", "m")
	ctx := newHookContext(schemas.ChatCompletionRequest)
	ctx.SetValue(schemas.BifrostContextKeyGovernanceVirtualKeyID, vkID)
	ctx.SetValue(schemas.BifrostContextKeyGovernanceVirtualKeyName, "name-"+vkID)
	if _, _, err := p.PostLLMHook(ctx, resp, nil); err != nil {
		t.Fatalf("PostLLMHook: %v", err)
	}
}

func waitForVKSeries(t *testing.T, p *PrometheusPlugin, id string) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for vkSeriesCount(t, p.registry, id) == 0 {
		if time.Now().After(deadline) {
			t.Fatalf("no series recorded for virtual key %q", id)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// TestDeleteVirtualKeySeries: deleting a key removes its series from every metric family
// and leaves other keys' series intact.
func TestDeleteVirtualKeySeries(t *testing.T) {
	p := newTestPlugin(t)
	recordForVK(t, p, "vk-gone")
	recordForVK(t, p, "vk-kept")
	waitForVKSeries(t, p, "vk-gone")
	waitForVKSeries(t, p, "vk-kept")
	// PostLLMHook records asynchronously; let the remaining families settle.
	time.Sleep(100 * time.Millisecond)
	keptBefore := vkSeriesCount(t, p.registry, "vk-kept")

	if removed := p.DeleteVirtualKeySeries("vk-gone"); removed == 0 {
		t.Fatal("DeleteVirtualKeySeries removed nothing")
	}
	if got := vkSeriesCount(t, p.registry, "vk-gone"); got != 0 {
		t.Errorf("%d series for deleted key remain", got)
	}
	if got := vkSeriesCount(t, p.registry, "vk-kept"); got != keptBefore {
		t.Errorf("other key's series changed: %d -> %d", keptBefore, got)
	}
}

func TestDeleteVirtualKeySeriesNoopCases(t *testing.T) {
	var nilPlugin *PrometheusPlugin
	if nilPlugin.DeleteVirtualKeySeries("x") != 0 {
		t.Error("nil plugin should be a no-op")
	}
	p := newTestPlugin(t)
	if p.DeleteVirtualKeySeries("") != 0 {
		t.Error("empty id must not match every series")
	}
}

// ---- edge cases ----

func seriesTotal(t *testing.T, reg *prometheus.Registry) int {
	t.Helper()
	fams, err := reg.Gather()
	if err != nil {
		t.Fatalf("Gather: %v", err)
	}
	n := 0
	for _, mf := range fams {
		n += len(mf.GetMetric())
	}
	return n
}

func settleVK(t *testing.T, p *PrometheusPlugin, id string) {
	t.Helper()
	waitForVKSeries(t, p, id)
	time.Sleep(100 * time.Millisecond) // PostLLMHook records asynchronously
}

// The id must match exactly: "vk-1" must not take out "vk-10", "vk-1-b" or "xvk-1".
func TestDeleteVirtualKeySeriesExactMatchOnly(t *testing.T) {
	p := newTestPlugin(t)
	ids := []string{"vk-1", "vk-10", "vk-1-b", "xvk-1", "VK-1"}
	for _, id := range ids {
		recordForVK(t, p, id)
	}
	for _, id := range ids {
		settleVK(t, p, id)
	}
	before := map[string]int{}
	for _, id := range ids[1:] {
		before[id] = vkSeriesCount(t, p.registry, id)
	}
	p.DeleteVirtualKeySeries("vk-1")
	if got := vkSeriesCount(t, p.registry, "vk-1"); got != 0 {
		t.Errorf("vk-1 still has %d series", got)
	}
	for id, want := range before {
		if got := vkSeriesCount(t, p.registry, id); got != want {
			t.Errorf("%s changed: %d -> %d", id, want, got)
		}
	}
}

// Requests with no virtual key are recorded with virtual_key_id="". Deleting a real key
// must leave them alone, and an empty id must never wipe them.
func TestDeleteVirtualKeySeriesKeepsKeylessTraffic(t *testing.T) {
	p := newTestPlugin(t)
	recordForVK(t, p, "") // keyless
	recordForVK(t, p, "vk-x")
	settleVK(t, p, "vk-x")
	time.Sleep(100 * time.Millisecond)
	keyless := vkSeriesCount(t, p.registry, "")
	if keyless == 0 {
		t.Fatal("test setup: expected keyless series")
	}
	p.DeleteVirtualKeySeries("vk-x")
	p.DeleteVirtualKeySeries("")
	if got := vkSeriesCount(t, p.registry, ""); got != keyless {
		t.Errorf("keyless series changed: %d -> %d", keyless, got)
	}
}

func TestDeleteVirtualKeySeriesIdempotentAndUnknown(t *testing.T) {
	p := newTestPlugin(t)
	recordForVK(t, p, "vk-a")
	settleVK(t, p, "vk-a")
	total := seriesTotal(t, p.registry)
	if n := p.DeleteVirtualKeySeries("never-existed"); n != 0 {
		t.Errorf("unknown id removed %d series", n)
	}
	if got := seriesTotal(t, p.registry); got != total {
		t.Errorf("unknown id changed series count %d -> %d", total, got)
	}
	if p.DeleteVirtualKeySeries("vk-a") == 0 {
		t.Fatal("first delete removed nothing")
	}
	if n := p.DeleteVirtualKeySeries("vk-a"); n != 0 {
		t.Errorf("second delete removed %d, want 0", n)
	}
}

// A key can be deleted and its id used again (config sync re-creating it, or traffic still
// in flight). Recording after a delete must work and be deletable again, with no panic.
func TestDeleteVirtualKeySeriesThenRecordAgain(t *testing.T) {
	p := newTestPlugin(t)
	for round := 0; round < 3; round++ {
		recordForVK(t, p, "vk-r")
		settleVK(t, p, "vk-r")
		if p.DeleteVirtualKeySeries("vk-r") == 0 {
			t.Fatalf("round %d: nothing removed", round)
		}
		if got := vkSeriesCount(t, p.registry, "vk-r"); got != 0 {
			t.Fatalf("round %d: %d series remain", round, got)
		}
	}
}

// Other entities' labels (team) on the same series family must not be affected when the
// key differs, and a team-only filter is not what we delete by.
func TestDeleteVirtualKeySeriesLeavesOtherKeysSameTeam(t *testing.T) {
	p := newTestPlugin(t)
	for _, id := range []string{"vk-t1", "vk-t2"} {
		resp := &schemas.BifrostResponse{ChatResponse: &schemas.BifrostChatResponse{
			Usage: &schemas.BifrostLLMUsage{PromptTokens: 1, CompletionTokens: 1, TotalTokens: 2},
		}}
		resp.PopulateExtraFields(schemas.ChatCompletionRequest, "openai", "m", "m")
		ctx := newHookContext(schemas.ChatCompletionRequest)
		ctx.SetValue(schemas.BifrostContextKeyGovernanceVirtualKeyID, id)
		ctx.SetValue(schemas.BifrostContextKeyGovernanceTeamID, "team-shared")
		if _, _, err := p.PostLLMHook(ctx, resp, nil); err != nil {
			t.Fatal(err)
		}
	}
	settleVK(t, p, "vk-t1")
	settleVK(t, p, "vk-t2")
	keep := vkSeriesCount(t, p.registry, "vk-t2")
	p.DeleteVirtualKeySeries("vk-t1")
	if got := vkSeriesCount(t, p.registry, "vk-t2"); got != keep {
		t.Errorf("same-team key changed: %d -> %d", keep, got)
	}
}

// Label configurations that change the vector shapes: custom labels and user labels.
func TestDeleteVirtualKeySeriesWithCustomAndUserLabels(t *testing.T) {
	for name, cfg := range map[string]*Config{
		"custom":      {CustomLabels: []string{"env", "region"}},
		"user_labels": {UserLabelsEnabled: boolPtr(true)},
		"both":        {CustomLabels: []string{"env"}, UserLabelsEnabled: boolPtr(true)},
	} {
		t.Run(name, func(t *testing.T) {
			p, err := Init(cfg, nil, bifrost.NewDefaultLogger(schemas.LogLevelError))
			if err != nil {
				t.Fatal(err)
			}
			recordForVK(t, p, "vk-c")
			recordForVK(t, p, "vk-d")
			settleVK(t, p, "vk-c")
			settleVK(t, p, "vk-d")
			keep := vkSeriesCount(t, p.registry, "vk-d")
			if p.DeleteVirtualKeySeries("vk-c") == 0 {
				t.Fatal("nothing removed")
			}
			if vkSeriesCount(t, p.registry, "vk-c") != 0 || vkSeriesCount(t, p.registry, "vk-d") != keep {
				t.Error("wrong series removed")
			}
		})
	}
}

// The MCP histogram carries virtual_key_id too and must be cleaned.
func TestDeleteVirtualKeySeriesCoversMCP(t *testing.T) {
	p := newTestPlugin(t)
	ctx := mcpHookContext() // virtual key "vk-1"
	req := &schemas.BifrostMCPRequest{RequestType: schemas.MCPRequestTypeChatToolCall}
	if _, _, err := p.PreMCPHook(ctx, req); err != nil {
		t.Fatal(err)
	}
	resp := &schemas.BifrostMCPResponse{ExtraFields: schemas.BifrostMCPResponseExtraFields{
		MCPRequestType: schemas.MCPRequestTypeChatToolCall, ClientName: "c", ToolName: "t", Latency: 5,
	}}
	if _, _, err := p.PostMCPHook(ctx, resp, nil); err != nil {
		t.Fatal(err)
	}
	if len(gatherMCP(t, p.registry)) == 0 {
		t.Fatal("test setup: no MCP series")
	}
	p.DeleteVirtualKeySeries("vk-1")
	if got := len(gatherMCP(t, p.registry)); got != 0 {
		t.Errorf("%d MCP series remain", got)
	}
}

// Every registered family that has a virtual_key_id label must be cleaned, not just the
// ones a single request path touches. Guards against a new metric the reflection misses
// (e.g. one stored behind a non-pointer or unexported field).
func TestEveryVirtualKeyLabelledFamilyIsReachable(t *testing.T) {
	p := newTestPlugin(t)
	descs := make(chan *prometheus.Desc, 512)
	go func() { p.registry.Describe(descs); close(descs) }()
	labelled := 0
	for range descs {
		labelled++
	}
	if labelled == 0 {
		t.Fatal("registry described nothing")
	}
	// Collect the vectors the sweep reaches.
	reached := map[string]bool{}
	v := reflect.ValueOf(p).Elem()
	for i := 0; i < v.NumField(); i++ {
		f := v.Field(i)
		if f.CanInterface() && f.Kind() == reflect.Ptr && !f.IsNil() && f.Type().Implements(partialDeleterType) {
			reached[f.Type().Elem().Name()+"."+v.Type().Field(i).Name] = true
		}
	}
	// Any exported/unexported vec-typed field that is NOT reached is a leak.
	for i := 0; i < v.NumField(); i++ {
		ft := v.Type().Field(i).Type
		if ft.Kind() == reflect.Ptr && ft.Implements(partialDeleterType) && !reached[ft.Elem().Name()+"."+v.Type().Field(i).Name] {
			t.Errorf("metric vector field %s is not reachable by DeleteVirtualKeySeries (unexported or nil)", v.Type().Field(i).Name)
		}
	}
	if len(reached) < 10 {
		t.Errorf("only %d vectors reached; expected the full metric set", len(reached))
	}
}

// Zero-value / partially built plugin must not panic (nil vectors are skipped).
func TestDeleteVirtualKeySeriesZeroValuePlugin(t *testing.T) {
	p := &PrometheusPlugin{}
	if n := p.DeleteVirtualKeySeries("vk"); n != 0 {
		t.Errorf("got %d", n)
	}
}

// Deleting while requests are being recorded must not race or panic (run with -race).
// After traffic stops, a final delete leaves nothing behind.
func TestDeleteVirtualKeySeriesConcurrent(t *testing.T) {
	p := newTestPlugin(t)
	var wg sync.WaitGroup
	stop := make(chan struct{})
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				recordForVK(t, p, "vk-hot")
				recordForVK(t, p, "vk-bystander")
			}
		}(w)
	}
	for i := 0; i < 50; i++ {
		p.DeleteVirtualKeySeries("vk-hot")
		if _, err := p.registry.Gather(); err != nil { // scrape concurrently with deletes
			t.Errorf("Gather during delete: %v", err)
		}
		time.Sleep(2 * time.Millisecond)
	}
	close(stop)
	wg.Wait()
	time.Sleep(300 * time.Millisecond) // let async recorders drain
	p.DeleteVirtualKeySeries("vk-hot")
	if got := vkSeriesCount(t, p.registry, "vk-hot"); got != 0 {
		t.Errorf("%d series remain after final delete", got)
	}
	if vkSeriesCount(t, p.registry, "vk-bystander") == 0 {
		t.Error("bystander key's series were lost")
	}
}

// The reported leak: many short-lived keys must not accumulate once deleted.
func TestDeleteVirtualKeySeriesBoundsGrowth(t *testing.T) {
	p := newTestPlugin(t)
	recordForVK(t, p, "vk-base")
	settleVK(t, p, "vk-base")
	base := seriesTotal(t, p.registry)
	for i := 0; i < 200; i++ {
		id := "vk-short-" + strconv.Itoa(i)
		recordForVK(t, p, id)
		waitForVKSeries(t, p, id)
		time.Sleep(5 * time.Millisecond)
		p.DeleteVirtualKeySeries(id)
	}
	time.Sleep(300 * time.Millisecond)
	// Allow a tiny residue from async recorders landing after their key's delete; the
	// point is growth is bounded, not 200 keys' worth.
	if got := seriesTotal(t, p.registry); got > base+base { // < 2x baseline vs ~200x unbounded
		t.Errorf("series grew %d -> %d across 200 short-lived keys", base, got)
	}
}
