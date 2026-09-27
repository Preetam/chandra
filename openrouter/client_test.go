package openrouter

import "testing"

func TestIs429Code(t *testing.T) {
	if !is429Code(float64(429)) {
		t.Fatal("float64 429")
	}
	if !is429Code(429) {
		t.Fatal("int 429")
	}
	if is429Code(float64(500)) {
		t.Fatal("500 should not be 429")
	}
}

func TestIsRateLimitHTTP(t *testing.T) {
	if !isRateLimitHTTP(429, nil) {
		t.Fatal("http 429")
	}
	if !isRateLimitHTTP(200, &APIError{Message: "x", Code: float64(429)}) {
		t.Fatal("json code 429")
	}
	if isRateLimitHTTP(200, &APIError{Message: "x", Code: float64(400)}) {
		t.Fatal("400 not rate limit")
	}
}
