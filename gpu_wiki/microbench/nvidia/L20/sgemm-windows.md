# L20 · LeetCUDA 的 SGEMM 形状、精度与流水配置

[L20 卡档](../../../hardware/nvidia/L20_hardware_datasheet.md) · [Wiki 入口](../../../README.md) · [作者设备说明](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/README.md?plain=1#L32-L33) · [LeetCUDA GPL 3](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L5)

<a id="timings-sgemm"></a>

## sgemm

作者在性能说明中具名 L20，展示命令指定 Ada，逐窗口没有单独的 device 查询。FP32 CUDA core 和 TF32 路径各有各自的 cuBLAS 对照。4096×4096×2048 时 FP32 双缓冲 1.877713 ms，FP32 cuBLAS 2.229022 ms；TF32 二级流水加动态 shared 与 swizzle 512 的窗口为 1.627850 ms，不能由这个整核差值单独推算某种指令延迟。

[作者计时程序](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/sgemm.py#L44-L94) · [各配置原输出](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/README.md?plain=1#L168-L650)

每格依次给平均 ms / 作者 TFLOP/s / swizzle 参数；NOOP 为该窗未使用 swizzle。

<details>
<summary>M=4096, N=4096, K=2048；M=4096, N=4096, K=4096；M=4096, N=4096, K=8192</summary>

| 实现（ms） | M=4096, N=4096, K=2048 | M=4096, N=4096, K=4096 | M=4096, N=4096, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-168"></a>2.428984 / 28.29 / NOOP | <a id="leet-sgemm-186"></a>4.822254 / 28.50 / NOOP | <a id="leet-sgemm-204"></a>9.974384 / 27.56 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-169"></a>2.112817 / 32.53 / NOOP | <a id="leet-sgemm-187"></a>4.319739 / 31.82 / NOOP | <a id="leet-sgemm-205"></a>8.764767 / 31.36 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-170"></a>1.877713 / 36.60 / NOOP | <a id="leet-sgemm-188"></a>3.906702 / 35.18 / NOOP | <a id="leet-sgemm-206"></a>8.941769 / 30.74 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-171"></a>2.229022 / 30.83 / NOOP | <a id="leet-sgemm-189"></a>4.850530 / 28.33 / NOOP | <a id="leet-sgemm-207"></a>7.849812 / 35.02 / NOOP |
| out_f32_th | <a id="leet-sgemm-172"></a>1.778435 / 38.64 / NOOP | <a id="leet-sgemm-190"></a>3.584909 / 38.34 / NOOP | <a id="leet-sgemm-208"></a>7.393693 / 37.18 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-174"></a>2.035927 / 33.75 / NOOP | <a id="leet-sgemm-192"></a>4.346919 / 31.62 / NOOP | <a id="leet-sgemm-210"></a>8.627605 / 31.86 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-175"></a>1.670312 / 41.14 / NOOP | <a id="leet-sgemm-193"></a>3.493309 / 39.34 / NOOP | <a id="leet-sgemm-211"></a>6.934285 / 39.64 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-176"></a>1.820373 / 37.75 / NOOP | <a id="leet-sgemm-194"></a>3.765821 / 36.50 / NOOP | <a id="leet-sgemm-212"></a>7.462024 / 36.84 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-177"></a>1.646137 / 41.75 / NOOP | <a id="leet-sgemm-195"></a>3.599095 / 38.19 / NOOP | <a id="leet-sgemm-213"></a>6.970906 / 39.43 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-178"></a>2.027678 / 33.89 / 512 | <a id="leet-sgemm-196"></a>4.048442 / 33.95 / 512 | <a id="leet-sgemm-214"></a>8.261394 / 33.27 / 512 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-179"></a>1.640319 / 41.89 / 512 | <a id="leet-sgemm-197"></a>3.320336 / 41.39 / 512 | <a id="leet-sgemm-215"></a>6.864094 / 40.05 / 512 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-180"></a>1.807355 / 38.02 / 512 | <a id="leet-sgemm-198"></a>3.658032 / 37.57 / 512 | <a id="leet-sgemm-216"></a>7.449316 / 36.90 / 512 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-181"></a>1.627850 / 42.21 / 512 | <a id="leet-sgemm-199"></a>3.310155 / 41.52 / 512 | <a id="leet-sgemm-217"></a>6.867933 / 40.02 / 512 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-182"></a>7.086372 / 9.70 / NOOP | <a id="leet-sgemm-200"></a>2.807903 / 48.95 / NOOP | <a id="leet-sgemm-218"></a>5.459380 / 50.35 / NOOP |

</details>

<details>
<summary>M=4096, N=8192, K=2048；M=4096, N=8192, K=4096；M=4096, N=8192, K=8192</summary>

| 实现（ms） | M=4096, N=8192, K=2048 | M=4096, N=8192, K=4096 | M=4096, N=8192, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-222"></a>4.638457 / 29.63 / NOOP | <a id="leet-sgemm-240"></a>9.912538 / 27.73 / NOOP | <a id="leet-sgemm-258"></a>20.20986 / 27.20 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-223"></a>4.083228 / 33.66 / NOOP | <a id="leet-sgemm-241"></a>8.917999 / 30.82 / NOOP | <a id="leet-sgemm-259"></a>18.03719 / 30.48 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-224"></a>3.705859 / 37.09 / NOOP | <a id="leet-sgemm-242"></a>8.958077 / 30.68 / NOOP | <a id="leet-sgemm-260"></a>18.61379 / 29.53 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-225"></a>4.071259 / 33.76 / NOOP | <a id="leet-sgemm-243"></a>7.909870 / 34.75 / NOOP | <a id="leet-sgemm-261"></a>15.54746 / 35.36 / NOOP |
| out_f32_th | <a id="leet-sgemm-226"></a>3.648686 / 37.67 / NOOP | <a id="leet-sgemm-244"></a>7.236218 / 37.99 / NOOP | <a id="leet-sgemm-262"></a>15.30375 / 35.92 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-228"></a>3.987336 / 34.47 / NOOP | <a id="leet-sgemm-246"></a>7.893776 / 34.82 / NOOP | <a id="leet-sgemm-264"></a>15.66731 / 35.09 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-229"></a>3.204703 / 42.89 / NOOP | <a id="leet-sgemm-247"></a>6.559514 / 41.91 / NOOP | <a id="leet-sgemm-265"></a>13.19141 / 41.68 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-230"></a>3.465056 / 39.66 / NOOP | <a id="leet-sgemm-248"></a>6.930255 / 39.66 / NOOP | <a id="leet-sgemm-266"></a>13.83848 / 39.73 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-231"></a>3.179168 / 43.23 / NOOP | <a id="leet-sgemm-249"></a>6.577444 / 41.79 / NOOP | <a id="leet-sgemm-267"></a>13.15524 / 41.79 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-232"></a>3.828763 / 35.90 / 1024 | <a id="leet-sgemm-250"></a>7.675647 / 35.81 / 1024 | <a id="leet-sgemm-268"></a>15.49148 / 35.49 / 1024 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-233"></a>3.141665 / 43.75 / 1024 | <a id="leet-sgemm-251"></a>6.308770 / 43.57 / 1024 | <a id="leet-sgemm-269"></a>12.80868 / 42.92 / 1024 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-234"></a>3.441977 / 39.93 / 1024 | <a id="leet-sgemm-252"></a>6.884336 / 39.93 / 1024 | <a id="leet-sgemm-270"></a>13.90929 / 39.52 / 1024 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-235"></a>3.152799 / 43.59 / 1024 | <a id="leet-sgemm-253"></a>6.305503 / 43.59 / 1024 | <a id="leet-sgemm-271"></a>12.78388 / 43.00 / 1024 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-236"></a>2.859544 / 48.06 / NOOP | <a id="leet-sgemm-254"></a>5.328726 / 51.58 / NOOP | <a id="leet-sgemm-272"></a>10.33768 / 53.18 / NOOP |

</details>

<details>
<summary>M=4096, N=16384, K=2048；M=4096, N=16384, K=4096；M=4096, N=16384, K=8192</summary>

| 实现（ms） | M=4096, N=16384, K=2048 | M=4096, N=16384, K=4096 | M=4096, N=16384, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-276"></a>9.941315 / 27.65 / NOOP | <a id="leet-sgemm-294"></a>20.19996 / 27.22 / NOOP | <a id="leet-sgemm-312"></a>40.22870 / 27.33 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-277"></a>9.267258 / 29.66 / NOOP | <a id="leet-sgemm-295"></a>18.53487 / 29.66 / NOOP | <a id="leet-sgemm-313"></a>39.04280 / 28.16 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-278"></a>9.232449 / 29.77 / NOOP | <a id="leet-sgemm-296"></a>18.93479 / 29.03 / NOOP | <a id="leet-sgemm-314"></a>39.80977 / 27.62 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-279"></a>7.846927 / 35.03 / NOOP | <a id="leet-sgemm-297"></a>14.90321 / 36.89 / NOOP | <a id="leet-sgemm-315"></a>28.38425 / 38.74 / NOOP |
| out_f32_th | <a id="leet-sgemm-280"></a>7.085800 / 38.79 / NOOP | <a id="leet-sgemm-298"></a>14.38026 / 38.23 / NOOP | <a id="leet-sgemm-316"></a>29.08875 / 37.80 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-282"></a>7.701039 / 35.69 / NOOP | <a id="leet-sgemm-300"></a>15.34090 / 35.84 / NOOP | <a id="leet-sgemm-318"></a>30.07037 / 36.56 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-283"></a>6.537389 / 42.05 / NOOP | <a id="leet-sgemm-301"></a>12.95042 / 42.45 / NOOP | <a id="leet-sgemm-319"></a>26.02388 / 42.25 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-284"></a>6.712508 / 40.95 / NOOP | <a id="leet-sgemm-302"></a>13.73360 / 40.03 / NOOP | <a id="leet-sgemm-320"></a>27.45041 / 40.05 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-285"></a>6.550049 / 41.97 / NOOP | <a id="leet-sgemm-303"></a>12.93442 / 42.50 / NOOP | <a id="leet-sgemm-321"></a>26.32236 / 41.77 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-286"></a>7.554650 / 36.39 / 2048 | <a id="leet-sgemm-304"></a>15.03224 / 36.57 / 2048 | <a id="leet-sgemm-322"></a>30.09891 / 36.53 / 2048 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-287"></a>6.168079 / 44.56 / 2048 | <a id="leet-sgemm-305"></a>12.34993 / 44.51 / 2048 | <a id="leet-sgemm-323"></a>24.76131 / 44.40 / 2048 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-288"></a>6.722187 / 40.89 / 2048 | <a id="leet-sgemm-306"></a>13.40029 / 41.03 / 2048 | <a id="leet-sgemm-324"></a>26.82106 / 40.99 / 2048 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-289"></a>6.171321 / 44.54 / 2048 | <a id="leet-sgemm-307"></a>12.32724 / 44.60 / 2048 | <a id="leet-sgemm-325"></a>24.67982 / 44.55 / 2048 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-290"></a>5.131006 / 53.57 / NOOP | <a id="leet-sgemm-308"></a>9.960341 / 55.19 / NOOP | <a id="leet-sgemm-326"></a>19.58444 / 56.14 / NOOP |

</details>

<details>
<summary>M=8192, N=4096, K=2048；M=8192, N=4096, K=4096；M=8192, N=4096, K=8192</summary>

| 实现（ms） | M=8192, N=4096, K=2048 | M=8192, N=4096, K=4096 | M=8192, N=4096, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-330"></a>4.644012 / 29.59 / NOOP | <a id="leet-sgemm-348"></a>9.283566 / 29.61 / NOOP | <a id="leet-sgemm-366"></a>19.66500 / 27.96 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-331"></a>4.165029 / 33.00 / NOOP | <a id="leet-sgemm-349"></a>8.359241 / 32.88 / NOOP | <a id="leet-sgemm-367"></a>17.24970 / 31.87 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-332"></a>3.532195 / 38.91 / NOOP | <a id="leet-sgemm-350"></a>7.493996 / 36.68 / NOOP | <a id="leet-sgemm-368"></a>17.30856 / 31.76 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-333"></a>4.056715 / 33.88 / NOOP | <a id="leet-sgemm-351"></a>7.483124 / 36.73 / NOOP | <a id="leet-sgemm-369"></a>15.01247 / 36.62 / NOOP |
| out_f32_th | <a id="leet-sgemm-334"></a>3.668260 / 37.47 / NOOP | <a id="leet-sgemm-352"></a>7.139444 / 38.50 / NOOP | <a id="leet-sgemm-370"></a>14.77088 / 37.22 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-336"></a>4.008388 / 34.29 / NOOP | <a id="leet-sgemm-354"></a>7.942914 / 34.61 / NOOP | <a id="leet-sgemm-372"></a>15.61958 / 35.20 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-337"></a>3.218698 / 42.70 / NOOP | <a id="leet-sgemm-355"></a>6.454420 / 42.59 / NOOP | <a id="leet-sgemm-373"></a>13.11204 / 41.93 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-338"></a>3.489041 / 39.39 / NOOP | <a id="leet-sgemm-356"></a>7.018256 / 39.17 / NOOP | <a id="leet-sgemm-374"></a>13.86370 / 39.65 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-339"></a>3.196096 / 43.00 / NOOP | <a id="leet-sgemm-357"></a>6.443977 / 42.66 / NOOP | <a id="leet-sgemm-375"></a>13.01887 / 42.23 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-340"></a>3.782248 / 36.34 / 512 | <a id="leet-sgemm-358"></a>7.723641 / 35.59 / 512 | <a id="leet-sgemm-376"></a>15.49036 / 35.49 / 512 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-341"></a>3.096580 / 44.38 / 512 | <a id="leet-sgemm-359"></a>6.369042 / 43.16 / 512 | <a id="leet-sgemm-377"></a>12.93551 / 42.50 / 512 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-342"></a>3.394317 / 40.49 / 512 | <a id="leet-sgemm-360"></a>6.931543 / 39.66 / 512 | <a id="leet-sgemm-378"></a>13.91084 / 39.52 / 512 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-343"></a>3.095269 / 44.40 / 512 | <a id="leet-sgemm-361"></a>6.361842 / 43.21 / 512 | <a id="leet-sgemm-379"></a>12.87522 / 42.70 / 512 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-344"></a>11.76311 / 11.68 / NOOP | <a id="leet-sgemm-362"></a>5.284237 / 52.02 / NOOP | <a id="leet-sgemm-380"></a>10.32779 / 53.23 / NOOP |

</details>

<details>
<summary>M=8192, N=8192, K=2048；M=8192, N=8192, K=4096；M=8192, N=8192, K=8192</summary>

| 实现（ms） | M=8192, N=8192, K=2048 | M=8192, N=8192, K=4096 | M=8192, N=8192, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-384"></a>9.005260 / 30.52 / NOOP | <a id="leet-sgemm-402"></a>19.40293 / 28.33 / NOOP | <a id="leet-sgemm-420"></a>39.05200 / 28.16 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-385"></a>8.109664 / 33.90 / NOOP | <a id="leet-sgemm-403"></a>17.21770 / 31.93 / NOOP | <a id="leet-sgemm-421"></a>36.05434 / 30.50 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-386"></a>7.237076 / 37.98 / NOOP | <a id="leet-sgemm-404"></a>17.95308 / 30.62 / NOOP | <a id="leet-sgemm-422"></a>36.42346 / 30.19 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-387"></a>7.283616 / 37.74 / NOOP | <a id="leet-sgemm-405"></a>14.42518 / 38.11 / NOOP | <a id="leet-sgemm-423"></a>28.22470 / 38.96 / NOOP |
| out_f32_th | <a id="leet-sgemm-388"></a>7.025599 / 39.13 / NOOP | <a id="leet-sgemm-406"></a>14.29438 / 38.46 / NOOP | <a id="leet-sgemm-424"></a>28.45404 / 38.64 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-390"></a>7.638692 / 35.98 / NOOP | <a id="leet-sgemm-408"></a>14.90476 / 36.88 / NOOP | <a id="leet-sgemm-426"></a>29.65857 / 37.07 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-391"></a>6.153583 / 44.67 / NOOP | <a id="leet-sgemm-409"></a>12.51502 / 43.93 / NOOP | <a id="leet-sgemm-427"></a>25.09703 / 43.81 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-392"></a>6.675100 / 41.18 / NOOP | <a id="leet-sgemm-410"></a>13.19789 / 41.65 / NOOP | <a id="leet-sgemm-428"></a>26.67160 / 41.22 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-393"></a>6.140279 / 44.77 / NOOP | <a id="leet-sgemm-411"></a>12.53654 / 43.85 / NOOP | <a id="leet-sgemm-429"></a>25.22740 / 43.58 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-394"></a>7.350254 / 37.40 / 1024 | <a id="leet-sgemm-412"></a>14.80431 / 37.13 / 1024 | <a id="leet-sgemm-430"></a>29.67340 / 37.05 / 1024 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-395"></a>6.009721 / 45.74 / 1024 | <a id="leet-sgemm-413"></a>12.12592 / 45.34 / 1024 | <a id="leet-sgemm-431"></a>24.31735 / 45.22 / 1024 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-396"></a>6.560659 / 41.90 / 1024 | <a id="leet-sgemm-414"></a>13.21063 / 41.61 / 1024 | <a id="leet-sgemm-432"></a>26.41408 / 41.63 / 1024 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-397"></a>6.008577 / 45.75 / 1024 | <a id="leet-sgemm-415"></a>12.12511 / 45.34 / 1024 | <a id="leet-sgemm-433"></a>24.30074 / 45.25 / 1024 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-398"></a>5.121445 / 53.67 / NOOP | <a id="leet-sgemm-416"></a>10.02106 / 54.86 / NOOP | <a id="leet-sgemm-434"></a>19.56663 / 56.19 / NOOP |

</details>

<details>
<summary>M=8192, N=16384, K=2048；M=8192, N=16384, K=4096；M=8192, N=16384, K=8192</summary>

| 实现（ms） | M=8192, N=16384, K=2048 | M=8192, N=16384, K=4096 | M=8192, N=16384, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-438"></a>19.93403 / 27.58 / NOOP | <a id="leet-sgemm-456"></a>40.03288 / 27.47 / NOOP | <a id="leet-sgemm-474"></a>81.30698 / 27.05 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-439"></a>17.85275 / 30.79 / NOOP | <a id="leet-sgemm-457"></a>39.52372 / 27.82 / NOOP | <a id="leet-sgemm-475"></a>75.78270 / 29.02 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-440"></a>17.60568 / 31.23 / NOOP | <a id="leet-sgemm-458"></a>37.59534 / 29.25 / NOOP | <a id="leet-sgemm-476"></a>75.56617 / 29.10 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-441"></a>14.66460 / 37.49 / NOOP | <a id="leet-sgemm-459"></a>27.83019 / 39.51 / NOOP | <a id="leet-sgemm-477"></a>56.42166 / 38.97 / NOOP |
| out_f32_th | <a id="leet-sgemm-442"></a>14.66336 / 37.49 / NOOP | <a id="leet-sgemm-460"></a>27.95956 / 39.33 / NOOP | <a id="leet-sgemm-478"></a>57.50610 / 38.24 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-444"></a>14.75033 / 37.27 / NOOP | <a id="leet-sgemm-462"></a>29.30724 / 37.52 / NOOP | <a id="leet-sgemm-480"></a>58.45718 / 37.62 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-445"></a>12.68918 / 43.32 / NOOP | <a id="leet-sgemm-463"></a>25.27904 / 43.49 / NOOP | <a id="leet-sgemm-481"></a>51.36411 / 42.81 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-446"></a>13.28039 / 41.40 / NOOP | <a id="leet-sgemm-464"></a>27.31575 / 40.25 / NOOP | <a id="leet-sgemm-482"></a>53.86862 / 40.82 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-447"></a>12.78223 / 43.01 / NOOP | <a id="leet-sgemm-465"></a>25.58822 / 42.97 / NOOP | <a id="leet-sgemm-483"></a>51.22380 / 42.93 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-448"></a>14.66119 / 37.50 / 2048 | <a id="leet-sgemm-466"></a>29.27069 / 37.56 / 2048 | <a id="leet-sgemm-484"></a>58.32481 / 37.70 / 2048 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-449"></a>11.99231 / 45.84 / 2048 | <a id="leet-sgemm-467"></a>23.81775 / 46.16 / 2048 | <a id="leet-sgemm-485"></a>47.85780 / 45.95 / 2048 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-450"></a>13.03169 / 42.19 / 2048 | <a id="leet-sgemm-468"></a>26.00069 / 42.29 / 2048 | <a id="leet-sgemm-486"></a>51.81453 / 42.44 / 2048 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-451"></a>11.96327 / 45.95 / 2048 | <a id="leet-sgemm-469"></a>23.87239 / 46.06 / 2048 | <a id="leet-sgemm-487"></a>47.76165 / 46.04 / 2048 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-452"></a>9.859824 / 55.76 / NOOP | <a id="leet-sgemm-470"></a>19.24333 / 57.14 / NOOP | <a id="leet-sgemm-488"></a>38.08858 / 57.73 / NOOP |

</details>

<details>
<summary>M=16384, N=4096, K=2048；M=16384, N=4096, K=4096；M=16384, N=4096, K=8192</summary>

| 实现（ms） | M=16384, N=4096, K=2048 | M=16384, N=4096, K=4096 | M=16384, N=4096, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-492"></a>9.190845 / 29.91 / NOOP | <a id="leet-sgemm-510"></a>18.67318 / 29.44 / NOOP | <a id="leet-sgemm-528"></a>38.72056 / 28.40 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-493"></a>8.345413 / 32.94 / NOOP | <a id="leet-sgemm-511"></a>16.58837 / 33.14 / NOOP | <a id="leet-sgemm-529"></a>34.69905 / 31.69 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-494"></a>7.679963 / 35.79 / NOOP | <a id="leet-sgemm-512"></a>16.44637 / 33.43 / NOOP | <a id="leet-sgemm-530"></a>36.12399 / 30.44 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-495"></a>7.500529 / 36.65 / NOOP | <a id="leet-sgemm-513"></a>14.57281 / 37.72 / NOOP | <a id="leet-sgemm-531"></a>28.58903 / 38.46 / NOOP |
| out_f32_th | <a id="leet-sgemm-496"></a>7.146787 / 38.46 / NOOP | <a id="leet-sgemm-514"></a>14.51504 / 37.87 / NOOP | <a id="leet-sgemm-532"></a>28.67548 / 38.34 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-498"></a>7.968235 / 34.50 / NOOP | <a id="leet-sgemm-516"></a>15.47667 / 35.52 / NOOP | <a id="leet-sgemm-534"></a>30.18698 / 36.42 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-499"></a>6.254506 / 43.95 / NOOP | <a id="leet-sgemm-517"></a>12.47291 / 44.08 / NOOP | <a id="leet-sgemm-535"></a>25.13649 / 43.74 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-500"></a>6.782460 / 40.53 / NOOP | <a id="leet-sgemm-518"></a>13.44106 / 40.90 / NOOP | <a id="leet-sgemm-536"></a>26.80773 / 41.01 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-501"></a>6.247973 / 43.99 / NOOP | <a id="leet-sgemm-519"></a>12.39275 / 44.36 / NOOP | <a id="leet-sgemm-537"></a>25.33824 / 43.39 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-502"></a>7.488203 / 36.71 / 512 | <a id="leet-sgemm-520"></a>14.96281 / 36.74 / 512 | <a id="leet-sgemm-538"></a>30.06722 / 36.57 / 512 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-503"></a>6.200075 / 44.33 / 512 | <a id="leet-sgemm-521"></a>12.40277 / 44.33 / 512 | <a id="leet-sgemm-539"></a>25.04580 / 43.90 / 512 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-504"></a>6.759619 / 40.66 / 512 | <a id="leet-sgemm-522"></a>13.47801 / 40.79 / 512 | <a id="leet-sgemm-540"></a>26.84135 / 40.96 / 512 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-505"></a>6.231451 / 44.11 / 512 | <a id="leet-sgemm-523"></a>12.43972 / 44.19 / 512 | <a id="leet-sgemm-541"></a>24.95355 / 44.06 / 512 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-506"></a>5.184912 / 53.01 / NOOP | <a id="leet-sgemm-524"></a>10.85467 / 50.65 / NOOP | <a id="leet-sgemm-542"></a>19.74155 / 55.70 / NOOP |

</details>

<details>
<summary>M=16384, N=8192, K=2048；M=16384, N=8192, K=4096；M=16384, N=8192, K=8192</summary>

| 实现（ms） | M=16384, N=8192, K=2048 | M=16384, N=8192, K=4096 | M=16384, N=8192, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-546"></a>18.36364 / 29.94 / NOOP | <a id="leet-sgemm-564"></a>39.44745 / 27.87 / NOOP | <a id="leet-sgemm-582"></a>79.11319 / 27.80 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-547"></a>16.34912 / 33.63 / NOOP | <a id="leet-sgemm-565"></a>35.19003 / 31.24 / NOOP | <a id="leet-sgemm-583"></a>70.98405 / 30.98 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-548"></a>14.82284 / 37.09 / NOOP | <a id="leet-sgemm-566"></a>36.57977 / 30.06 / NOOP | <a id="leet-sgemm-584"></a>71.76809 / 30.64 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-549"></a>14.45541 / 38.03 / NOOP | <a id="leet-sgemm-567"></a>27.93822 / 39.36 / NOOP | <a id="leet-sgemm-585"></a>55.91969 / 39.32 / NOOP |
| out_f32_th | <a id="leet-sgemm-550"></a>14.56203 / 37.75 / NOOP | <a id="leet-sgemm-568"></a>27.93700 / 39.36 / NOOP | <a id="leet-sgemm-586"></a>56.78405 / 38.73 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-552"></a>14.91312 / 36.86 / NOOP | <a id="leet-sgemm-570"></a>29.24573 / 37.60 / NOOP | <a id="leet-sgemm-588"></a>58.23874 / 37.76 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-553"></a>12.08066 / 45.51 / NOOP | <a id="leet-sgemm-571"></a>24.57020 / 44.75 / NOOP | <a id="leet-sgemm-589"></a>49.20217 / 44.69 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-554"></a>13.07072 / 42.06 / NOOP | <a id="leet-sgemm-572"></a>26.55055 / 41.41 / NOOP | <a id="leet-sgemm-590"></a>53.33271 / 41.23 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-555"></a>12.01016 / 45.77 / NOOP | <a id="leet-sgemm-573"></a>24.88572 / 44.18 / NOOP | <a id="leet-sgemm-591"></a>49.59840 / 44.34 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-556"></a>14.58058 / 37.70 / 1024 | <a id="leet-sgemm-574"></a>29.28466 / 37.55 / 1024 | <a id="leet-sgemm-592"></a>58.33761 / 37.69 / 1024 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-557"></a>12.01112 / 45.77 / 1024 | <a id="leet-sgemm-575"></a>23.89683 / 46.01 / 1024 | <a id="leet-sgemm-593"></a>47.81997 / 45.99 / 1024 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-558"></a>13.10825 / 41.94 / 1024 | <a id="leet-sgemm-576"></a>26.11415 / 42.10 / 1024 | <a id="leet-sgemm-594"></a>51.88267 / 42.38 / 1024 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-559"></a>12.03854 / 45.67 / 1024 | <a id="leet-sgemm-577"></a>23.87890 / 46.05 / 1024 | <a id="leet-sgemm-595"></a>47.80828 / 46.00 / 1024 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-560"></a>9.944319 / 55.28 / NOOP | <a id="leet-sgemm-578"></a>19.27731 / 57.04 / NOOP | <a id="leet-sgemm-596"></a>38.11509 / 57.69 / NOOP |

</details>

<details>
<summary>M=16384, N=16384, K=2048；M=16384, N=16384, K=4096；M=16384, N=16384, K=8192</summary>

| 实现（ms） | M=16384, N=16384, K=2048 | M=16384, N=16384, K=4096 | M=16384, N=16384, K=8192 |
| --- | --- | --- | --- |
| out_f32x4(t8x8sk) | <a id="leet-sgemm-600"></a>40.08102 / 27.43 / NOOP | <a id="leet-sgemm-618"></a>81.40509 / 27.01 / NOOP | <a id="leet-sgemm-636"></a>162.8879 / 27.00 / NOOP |
| out_f32x4(t8x8bcf) | <a id="leet-sgemm-601"></a>39.66226 / 27.72 / NOOP | <a id="leet-sgemm-619"></a>75.39424 / 29.17 / NOOP | <a id="leet-sgemm-637"></a>151.1848 / 29.09 / NOOP |
| out_f32x4(t8x8dbuf) | <a id="leet-sgemm-602"></a>36.46554 / 30.15 / NOOP | <a id="leet-sgemm-620"></a>75.67217 / 29.06 / NOOP | <a id="leet-sgemm-638"></a>151.3025 / 29.07 / NOOP |
| out_f32(cublas) | <a id="leet-sgemm-603"></a>28.34019 / 38.80 / NOOP | <a id="leet-sgemm-621"></a>55.54578 / 39.59 / NOOP | <a id="leet-sgemm-639"></a>112.4181 / 39.12 / NOOP |
| out_f32_th | <a id="leet-sgemm-604"></a>28.30972 / 38.84 / NOOP | <a id="leet-sgemm-622"></a>56.35116 / 39.02 / NOOP | <a id="leet-sgemm-640"></a>112.4917 / 39.10 / NOOP |
| out_tf32(mma2x4+warp2x4+stage3) | <a id="leet-sgemm-606"></a>28.73399 / 38.27 / NOOP | <a id="leet-sgemm-624"></a>57.64467 / 38.15 / NOOP | <a id="leet-sgemm-642"></a>115.7331 / 38.00 / NOOP |
| out_tf32(mma2x4+warp2x4+stage2) | <a id="leet-sgemm-607"></a>25.33073 / 43.41 / NOOP | <a id="leet-sgemm-625"></a>50.40433 / 43.63 / NOOP | <a id="leet-sgemm-643"></a>100.3637 / 43.82 / NOOP |
| out_tf32(mma2x4+...+stage3+dsmem) | <a id="leet-sgemm-608"></a>26.69138 / 41.19 / NOOP | <a id="leet-sgemm-626"></a>53.50663 / 41.10 / NOOP | <a id="leet-sgemm-644"></a>106.3712 / 41.35 / NOOP |
| out_tf32(mma2x4+...+stage2+dsmem) | <a id="leet-sgemm-609"></a>25.41232 / 43.27 / NOOP | <a id="leet-sgemm-627"></a>50.22649 / 43.78 / NOOP | <a id="leet-sgemm-645"></a>102.4972 / 42.91 / NOOP |
| out_tf32(mma2x4+...+stage3+swizzle) | <a id="leet-sgemm-610"></a>28.79602 / 38.18 / 2048 | <a id="leet-sgemm-628"></a>57.27660 / 38.39 / 2048 | <a id="leet-sgemm-646"></a>114.2313 / 38.50 / 2048 |
| out_tf32(mma2x4+...+stage2+swizzle) | <a id="leet-sgemm-611"></a>23.39887 / 46.99 / 2048 | <a id="leet-sgemm-629"></a>46.61462 / 47.17 / 2048 | <a id="leet-sgemm-647"></a>93.91186 / 46.83 / 2048 |
| out_tf32(...+stage3+dsmem+swizzle) | <a id="leet-sgemm-612"></a>25.56235 / 43.01 / 2048 | <a id="leet-sgemm-630"></a>50.91807 / 43.19 / 2048 | <a id="leet-sgemm-648"></a>101.5390 / 43.31 / 2048 |
| out_tf32(...+stage2+dsmem+swizzle) | <a id="leet-sgemm-613"></a>23.46084 / 46.87 / 2048 | <a id="leet-sgemm-631"></a>46.73092 / 47.06 / 2048 | <a id="leet-sgemm-649"></a>93.69635 / 46.94 / 2048 |
| out_tf32(cublas+tf32) | <a id="leet-sgemm-614"></a>19.40128 / 56.67 / NOOP | <a id="leet-sgemm-632"></a>38.29209 / 57.43 / NOOP | <a id="leet-sgemm-650"></a>75.96850 / 57.89 / NOOP |

</details>

<a id="leet-sgemm-headline"></a>

## L20 的 SGEMM 中 FP32 和 TF32 应与哪一个基线比较？

作者在 L20 的性能说明中估计其 CUDA Core FP32 版本约为相应 cuBLAS 的 85%–90%，TF32 Tensor Core 路径约 80%；文中给 FP32/TF32 额定参照 59.8 TFLOP/s。下方每种 shape 的原窗口可独立检验。源表列 WMMA m16n16k16、MMA m16n8k16、128-bit 打包读取及 padding 作为实现能力对照；warp 的冲突需分别检查不同地址的 bank。 [作者原件](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/README.md?plain=1#L8-L42) · [原项目许可](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L4)
