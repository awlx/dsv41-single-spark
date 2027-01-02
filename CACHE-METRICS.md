# Cache metrics

The GLM, DeepSeek, Mistral Nano and Muse Glimmer recipes include
[cache-metrics.patch](cache-metrics.patch). The patch adds aggregate counters
to the existing `/metrics` response. It does not enable `/stats`, change
authentication or change the cache policy. Keep the metrics listener private.

| TensorFold metric | Meaning |
|---|---|
| `tensorfold:prompt_cache_evictions_total` | Prompt states removed from memory under pressure |
| `tensorfold:disk_cache_evictions_total` | States removed to meet the disk limit |
| `tensorfold:disk_cache_held_bytes` | Bytes charged to the disk cache |
| `tensorfold:disk_cache_capacity_bytes` | Disk cache limit |
| `tensorfold:disk_cache_written_bytes_total` | Bytes written to the disk cache |
| `tensorfold:disk_cache_read_bytes_total` | Bytes read from the disk cache |

GLM uses its native cache counts. Nano counts budget and slot evictions.
Glimmer counts copied states and parked slots reclaimed for pages or slots.
DeepSeek counts sessions that leave RAM, including successful transfers to
disk. Disk metrics appear only when a disk tier reports them. A state can
leave both tiers. Do not add the counters to count unique conversations.
Bytes written are not bytes evicted.

Use `increase(tensorfold:prompt_cache_evictions_total[1d])` for a rolling
day. Compare it with `tensorfold:prompt_cache_lookups_total{reason="evicted"}`
and `tensorfold:prompt_cache_lost_tokens_total{reason="evicted"}` where
available. Those counters measure later reuse, not state removals.

To test the response without a GPU, run this in the patched TensorFold tree:

```sh
zig test -lc -j1 --dep engine_api --dep sys -Mroot=zig/src/server/metrics.zig \
  --dep lanes --dep sys -Mengine_api=zig/src/core/engine_api.zig \
  -Mlanes=zig/src/core/lanes/lanes.zig -Msys=zig/src/platform/sys.zig \
  --test-filter 'render exposes aggregate'
```

Use [vllm-dashboard v0.2.4](https://github.com/awlx/vllm-dashboard/releases/tag/v0.2.4)
or later on the agents and collector. Leave `tensorfold_stats` off.
The exporter replaces `tensorfold:` with
`vllm_dashboard_model_` for the six metrics above.
