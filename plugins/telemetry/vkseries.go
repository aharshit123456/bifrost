package telemetry

import (
	"reflect"

	"github.com/prometheus/client_golang/prometheus"
)

// partialDeleter is implemented by every *prometheus.CounterVec, GaugeVec and HistogramVec.
type partialDeleter interface {
	DeletePartialMatch(labels prometheus.Labels) int
}

var partialDeleterType = reflect.TypeOf((*partialDeleter)(nil)).Elem()

// DeleteVirtualKeySeries drops every series labelled with the given virtual key id,
// across all metric vectors on the plugin, and returns how many were removed.
//
// Without this, series for a deleted virtual key stay in memory and on /metrics until
// restart, which grows without bound when keys are short-lived. Vectors are found by
// reflection so a metric added later is covered without touching this function.
// Vectors without a virtual_key_id label simply match nothing.
//
// A request still in flight for the key can re-create a series after this runs; that
// series is dropped by the next delete or restart, and is bounded to one per label set.
func (p *PrometheusPlugin) DeleteVirtualKeySeries(virtualKeyID string) int {
	if p == nil || virtualKeyID == "" {
		return 0
	}
	match := prometheus.Labels{"virtual_key_id": virtualKeyID}
	removed := 0
	v := reflect.ValueOf(p).Elem()
	for i := 0; i < v.NumField(); i++ {
		f := v.Field(i)
		if !f.CanInterface() || f.Kind() != reflect.Ptr || f.IsNil() || !f.Type().Implements(partialDeleterType) {
			continue
		}
		removed += f.Interface().(partialDeleter).DeletePartialMatch(match)
	}
	return removed
}
