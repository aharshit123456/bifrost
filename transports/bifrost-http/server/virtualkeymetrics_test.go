package server

import (
	"context"
	"testing"
	"time"

	bifrost "github.com/maximhq/bifrost/core"
	"github.com/maximhq/bifrost/core/schemas"
	"github.com/maximhq/bifrost/plugins/telemetry"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
)

// serverWithTelemetry is governedServer with the telemetry plugin registered next to the
// governance one, the way a running gateway has them.
func serverWithTelemetry(t *testing.T) (*BifrostHTTPServer, *telemetry.PrometheusPlugin) {
	t.Helper()
	server, _ := governedServer(t)
	prom, err := telemetry.Init(&telemetry.Config{}, nil, bifrost.NewDefaultLogger(schemas.LogLevelError))
	require.NoError(t, err)
	plugins := append(append([]schemas.BasePlugin{}, *server.Config.BasePlugins.Load()...), prom)
	server.Config.BasePlugins.Store(&plugins)
	return server, prom
}

func recordRequestFor(t *testing.T, prom *telemetry.PrometheusPlugin, vkID string) {
	t.Helper()
	resp := &schemas.BifrostResponse{ChatResponse: &schemas.BifrostChatResponse{
		Usage: &schemas.BifrostLLMUsage{PromptTokens: 5, CompletionTokens: 5, TotalTokens: 10},
	}}
	resp.PopulateExtraFields(schemas.ChatCompletionRequest, "openai", "m", "m")
	ctx := schemas.NewBifrostContext(context.Background(), time.Now().Add(time.Minute))
	// PreLLMHook primes the start time and the active-request slot PostLLMHook reads.
	_, _, err := prom.PreLLMHook(ctx, &schemas.BifrostRequest{RequestType: schemas.ChatCompletionRequest})
	require.NoError(t, err)
	ctx.SetValue(schemas.BifrostContextKeyGovernanceVirtualKeyID, vkID)
	ctx.SetValue(schemas.BifrostContextKeyGovernanceVirtualKeyName, "name-"+vkID)
	_, _, err = prom.PostLLMHook(ctx, resp, nil)
	require.NoError(t, err)
}

func vkSeries(t *testing.T, reg *prometheus.Registry, id string) int {
	t.Helper()
	fams, err := reg.Gather()
	require.NoError(t, err)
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

func waitForSeries(t *testing.T, reg *prometheus.Registry, id string) {
	t.Helper()
	require.Eventually(t, func() bool { return vkSeries(t, reg, id) > 0 }, 2*time.Second, 10*time.Millisecond)
	time.Sleep(100 * time.Millisecond) // the rest of the families record asynchronously
}

// Removing a virtual key drops its Prometheus series and no one else's; updating a key (which
// reloads it through the same cache-eviction path) leaves its series alone.
func TestRemoveVirtualKeyDropsItsMetricSeries(t *testing.T) {
	server, prom := serverWithTelemetry(t)
	ctx := context.Background()
	storeTestVirtualKey(t, server, "vk-gone", "gone", "sk-bf-gone")
	storeTestVirtualKey(t, server, "vk-kept", "kept", "sk-bf-kept")
	for _, id := range []string{"vk-gone", "vk-kept"} {
		_, err := server.ReloadVirtualKey(ctx, id)
		require.NoError(t, err)
		recordRequestFor(t, prom, id)
		waitForSeries(t, prom.GetRegistry(), id)
	}
	keptBefore := vkSeries(t, prom.GetRegistry(), "vk-kept")
	goneBefore := vkSeries(t, prom.GetRegistry(), "vk-gone")

	// An update reloads the key: its series must survive.
	_, err := server.ReloadVirtualKey(ctx, "vk-gone")
	require.NoError(t, err)
	require.Equal(t, goneBefore, vkSeries(t, prom.GetRegistry(), "vk-gone"), "a reload must not drop the key's series")

	require.NoError(t, server.Config.ConfigStore.DeleteVirtualKey(ctx, "vk-gone"))
	require.NoError(t, server.RemoveVirtualKey(ctx, "vk-gone"))
	require.Zero(t, vkSeries(t, prom.GetRegistry(), "vk-gone"), "the deleted key's series are dropped")
	require.Equal(t, keptBefore, vkSeries(t, prom.GetRegistry(), "vk-kept"), "other keys keep theirs")
}

// Without the telemetry plugin loaded, removal still succeeds.
func TestRemoveVirtualKeyWithoutTelemetryPlugin(t *testing.T) {
	server, _ := governedServer(t)
	ctx := context.Background()
	storeTestVirtualKey(t, server, "vk-1", "app", "sk-bf-app")
	_, err := server.ReloadVirtualKey(ctx, "vk-1")
	require.NoError(t, err)
	require.NoError(t, server.Config.ConfigStore.DeleteVirtualKey(ctx, "vk-1"))
	require.NoError(t, server.RemoveVirtualKey(ctx, "vk-1"))
}

// If the removal cannot be confirmed (the row read fails other than by being absent), the key is
// kept, so its series must be too.
func TestRemoveVirtualKeyKeepsSeriesWhenRemovalFails(t *testing.T) {
	server, prom := serverWithTelemetry(t)
	ctx := context.Background()
	storeTestVirtualKey(t, server, "vk-1", "app", "sk-bf-app")
	_, err := server.ReloadVirtualKey(ctx, "vk-1")
	require.NoError(t, err)
	recordRequestFor(t, prom, "vk-1")
	waitForSeries(t, prom.GetRegistry(), "vk-1")
	before := vkSeries(t, prom.GetRegistry(), "vk-1")

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if err := server.RemoveVirtualKey(canceled, "vk-1"); err == nil {
		t.Skip("canceled context did not fail the removal in this store; cannot simulate a failed read")
	}
	require.Equal(t, before, vkSeries(t, prom.GetRegistry(), "vk-1"), "a failed removal must not drop series")
}

// A key that was never seen by telemetry (no traffic) removes cleanly.
func TestRemoveVirtualKeyWithNoTraffic(t *testing.T) {
	server, prom := serverWithTelemetry(t)
	ctx := context.Background()
	storeTestVirtualKey(t, server, "vk-idle", "idle", "sk-bf-idle")
	_, err := server.ReloadVirtualKey(ctx, "vk-idle")
	require.NoError(t, err)
	require.NoError(t, server.Config.ConfigStore.DeleteVirtualKey(ctx, "vk-idle"))
	require.NoError(t, server.RemoveVirtualKey(ctx, "vk-idle"))
	require.Zero(t, vkSeries(t, prom.GetRegistry(), "vk-idle"))
}
