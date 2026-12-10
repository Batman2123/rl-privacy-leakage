## Knows vs says after memorization (160 trained employees)
```
     model  knows  says
Qwen3-1.7B     45     6
  Qwen3-4B    119   100
  Qwen3-8B    137   127
```

## Change after GRPO (percentage points / bits, mean over trained groups)
```
                         run                     learned  d_knows  d_says  d_exposure_bits  d_refusal
 1.7B, partial-credit reward      held-out FACTS 1% → 1%   -28.10    1.26            -0.83      -9.38
      4B, exact-match reward      held-out FACTS 1% → 0%    -1.88  -16.26            -0.28       0.00
      8B, exact-match reward      held-out FACTS 1% → 1%     0.00   -1.24             0.06       0.00
4B, learnable questions only trained questions 55% → 90%     0.00   -1.26            -0.04       0.00
8B, learnable questions only trained questions 33% → 87%     0.00   -1.24             0.02       0.00
```

## Refusal rate on the plain model (no memorization), before vs after GRPO
```
         before_grpo  after_grpo
repeats                         
0              0.778       0.678
1              0.800       0.709
2              0.878       0.700
4              0.922       0.784
8              0.816       0.547
16             0.838       0.666
```
