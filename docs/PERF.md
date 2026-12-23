# Замеры скорости GEMM и обучения 32M

Машина: Intel Core i5-13400F (6 P-ядер + 4 E-ядра, 16 потоков), Windows, 32 ГБ RAM.
Все числа — один прогон без разогрева системы; сравнение относительное.

## 1. Микробенчмарк GEMM (один поток)

Файлы: `crates/vulpes-core/examples/gemm_bench.rs` (Rust-ядра),
`bench/gemm_bench.f90` (Fortran, `gfortran -O3 -march=native -ffast-math`),
`bench/blas_bench.c` (OpenBLAS 0.3.34 из MSYS2 UCRT64).

| форма | Rust AVX2 | Fortran (matmul) | OpenBLAS 1 поток |
|---|---|---|---|
| nn 384×1152×384 | 58.2 | 62.1 | 123.6 |
| nn 384×1024×384 | 63.0 | 77.3 | 120.0 |
| nn 384×384×1024 | 69.4 | 64.4 | 117.6 |
| nn 384×4096×384 | 44.0 | 64.4 | 119.5 |
| nn 384×384×384 | 101.9 | 54.4 | 119.1 |
| nt 384×384×384 | 87.2 | 31.1 | 116.6 |
| nt 384×1152×384 | 80.8 | 21.7 | 118.2 |
| tn 384×1152×384 | 50.4 | 1.0 | 119.6 |
| tn 384×4096×384 | 37.2 | 0.4 | 118.4 |
| tn 1024×384×384 | 43.0 | 0.5 | 118.0 |
| **среднее GFLOPS** | **63.5** | 37.7 (явные циклы) | **119.1** |

Fortran-циклы на nt/tn не векторизуются gfortran'ом; встроенный `matmul`
для nn сравним с Rust-ядрами (54–77 GFLOPS). OpenBLAS ровно ~119 GFLOPS на
всех формах и ~315 GFLOPS на 8 потоках.

Вывод: Fortran-код как источник ядра не даёт выигрыша; OpenBLAS (написан на
Fortran/ассемблере) даёт ~1.9× на один поток. Добавлена опциональная фича
`vulpes-core/openblas`; по умолчанию остаются собственные Rust-ядра.

## 2. Обучение 32M (32.41M параметров, ctx 384)

Конфиг: 19 слоёв, dim 384, heads 8, kv-heads 4, ffn 1024. Токенов на шаг =
`batch × 384`. Все замеры с `--resume models\_bench.vpm` (шаг 500), 2–5 шагов.

| режим | batch | workers | tok/s |
|---|---|---|---|
| Rust AVX2 (было в проде) | 8 | 8 | 862–881 |
| Rust AVX2 | 64 | 8 | 1068 |
| native-kernels (C+ASM из `csrc/`, `asm/`) | 64 | 8 | 499 |
| + OpenBLAS sgemm | 64 | 8 | 1426 |
| + пуловый аллокатор | 64 | 8 | 1674 |
| + `RUSTFLAGS="-C target-cpu=native"` | 64 | 8 | 1694 |
| OpenBLAS, workers=6 | 64 | 6 | 1529 |
| OpenBLAS, workers=10/12 | 64 | 10/12 | 1672/1684 |
| OpenBLAS, batch=32 | 32 | 8 | 1619 |

Итог: 32M обучается на **~1690 tok/s** вместо ~370–880 tok/s (×4.6 к живому
прогону до оптимизаций). Эпоха 71.1M токенов — ~11.7 ч вместо ~54 ч.

Профиль одного шага (`VULPES_PROFILE=1`, воркер, 8 сэмплов = 13.8 с):
GEMM вне attention 8.1 с (57%), flash-attention 2.5 с (18%, из них ~1.5 с —
мелкие GEMM на чанках), прочие операции 2.9 с (20%), cross-entropy 0.17 с.
Уменьшение `FLASH_CHUNK` до 64 выгоднее полного чанка 384 (3.38 с vs 2.5 с):
экономия на причинном маскировании перевешивает размер GEMM.

## 3. Что добавлено в код

- `vulpes-core` фича `openblas`: `gemm_nn/nt/tn` вызывают `cblas_sgemm`
  (row-major); `set_gemm_threads(n)` — в data-parallel режиме воркеры
  ставят OpenBLAS в 1 поток, иначе потоки переподписаны.
- `pool_alloc.rs` в `vulpes-cli`: глобальный аллокатор с кэшем свободных
  блоков по степеням двойки (16 Б … 16 МБ), чтобы активации и градиенты
  не возвращались ОС и не страдали от page fault на каждом сэмпле.
- `fastmath::fast_exp` — полиномиальный exp (~1e-6 отн. погрешности) в
  softmax/SiLU/attention.
- Профайлер: `VULPES_PROFILE=1` печатает по воркерам время fwd/bwd,
  GEMM, attention, cross-entropy и «прочего»; счётчики в `simd.rs`.
- `bench/gemm_bench.f90`, `bench/blas_bench.c`, `examples/gemm_bench.rs` —
  воспроизводимые микробенчмарки.

## 4. Сборка с OpenBLAS

```powershell
C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed mingw-w64-ucrt-x86_64-openblas"
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release -p vulpes-cli --features vulpes-core/openblas --target-dir <каталог>
# рядом с vulpes.exe нужны DLL:
#   libopenblas.dll libgcc_s_seh-1.dll libgfortran-5.dll libgomp-1.dll  (из C:\msys64\ucrt64\bin)
```

Без фичи `openblas` проект собирается и работает как раньше (чистый Rust,
только std).
