package main

import (
	"slices"
	"testing"
)

func TestParseProviderConfig(t *testing.T) {
	if got := parseProviderConfig(""); got == nil || !slices.Equal(got.Order, defaultProviderOrder) || got.AllowFallbacks == nil || !*got.AllowFallbacks {
		t.Fatalf("unset: want default order with fallbacks, got %+v", got)
	}
	for _, raw := range []string{"auto", "NONE", " auto "} {
		if got := parseProviderConfig(raw); got != nil {
			t.Fatalf("%q: want nil (unpinned), got %+v", raw, got)
		}
	}
	if got := parseProviderConfig(" together , deepinfra ,"); got == nil || !slices.Equal(got.Order, []string{"together", "deepinfra"}) {
		t.Fatalf("override: got %+v", got)
	}
}
