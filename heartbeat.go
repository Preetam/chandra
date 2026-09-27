package main

import (
	"context"
	"fmt"
	"os"
	"sync"
	"time"
)

var dataMu sync.Mutex

const (
	heartbeatInterval = 1 * time.Hour
	heartbeatTick     = 15 * time.Minute
	heartbeatStartH   = 9
	heartbeatEndH     = 21
)

func runHeartbeatLoop(ctx context.Context, state *State, layout DataLayout) {
	t := time.NewTicker(heartbeatTick)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			dataMu.Lock()
			runHeartbeatTick(state, layout)
			dataMu.Unlock()
		}
	}
}

// runHeartbeatTick expects dataMu locked.
func runHeartbeatTick(state *State, layout DataLayout) {
	loc := loadTimezone()
	now := time.Now().In(loc)
	if now.Hour() < heartbeatStartH || now.Hour() >= heartbeatEndH {
		return
	}
	if state.LastHeartbeatAt > 0 && now.Unix()-state.LastHeartbeatAt < int64(heartbeatInterval.Seconds()) {
		return
	}

	if key, err := maybeRollupWeekly(layout); err != nil {
		fmt.Fprintf(os.Stderr, "weekly rollup: %v\n", err)
	} else if key != "" {
		state.LastWeeklyISOWeek = key
	}

	state.LastHeartbeatAt = now.Unix()
	_ = saveState(layout.State, state)
}
