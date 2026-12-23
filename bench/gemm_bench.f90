! Fortran GEMM benchmark, column-major, to compare against vulpes-core AVX2 kernels.
! Build: gfortran -O3 -march=native -ffast-math -o bench_gemm.exe gemm_bench.f90
module gemm_bench_mod
  implicit none
contains

  ! C(m,n) = A(m,k) * B(k,n), dot-product order
  subroutine nn_dot(m, n, k, a, b, c)
    integer, intent(in) :: m, n, k
    real(4), intent(in) :: a(m, k), b(k, n)
    real(4), intent(out) :: c(m, n)
    integer :: i, j, p
    real(4) :: s
    do j = 1, n
      do i = 1, m
        s = 0.0_4
        do p = 1, k
          s = s + a(i, p) * b(p, j)
        end do
        c(i, j) = s
      end do
    end do
  end subroutine

  ! C(m,n) = A(m,k) * B(k,n), p-j-i order (i vectorized over contiguous columns)
  subroutine nn_pji(m, n, k, a, b, c)
    integer, intent(in) :: m, n, k
    real(4), intent(in) :: a(m, k), b(k, n)
    real(4), intent(out) :: c(m, n)
    integer :: i, j, p
    c = 0.0_4
    do p = 1, k
      do j = 1, n
        do i = 1, m
          c(i, j) = c(i, j) + a(i, p) * b(p, j)
        end do
      end do
    end do
  end subroutine

  ! C(m,n) = A(m,k) * B(n,k)^T, p-j-i order (i vectorized)
  subroutine nt_loop(m, n, k, a, b, c)
    integer, intent(in) :: m, n, k
    real(4), intent(in) :: a(m, k), b(n, k)
    real(4), intent(out) :: c(m, n)
    integer :: i, j, p
    real(4) :: bv
    c = 0.0_4
    do p = 1, k
      do j = 1, n
        bv = b(j, p)
        do i = 1, m
          c(i, j) = c(i, j) + a(i, p) * bv
        end do
      end do
    end do
  end subroutine

  ! C(m,n) = A(k,m)^T * B(k,n), p-i-j order (j vectorized)
  subroutine tn_loop(m, n, k, a, b, c)
    integer, intent(in) :: m, n, k
    real(4), intent(in) :: a(k, m), b(k, n)
    real(4), intent(out) :: c(m, n)
    integer :: i, j, p
    real(4) :: av
    c = 0.0_4
    do p = 1, k
      do i = 1, m
        av = a(p, i)
        do j = 1, n
          c(i, j) = c(i, j) + av * b(p, j)
        end do
      end do
    end do
  end subroutine

  subroutine fill_rand(x, lfsr)
    real(4), intent(out) :: x(:)
    integer, intent(inout) :: lfsr
    integer :: i, n
    n = size(x)
    do i = 1, n
      lfsr = ieor(lfsr, ishft(lfsr, 13))
      lfsr = ieor(lfsr, ishft(lfsr, -17))
      lfsr = ieor(lfsr, ishft(lfsr, 5))
      x(i) = real(ishft(lfsr, -8), 4) / 16777216.0_4 - 0.5_4
    end do
  end subroutine
end module

program gemm_bench
  use gemm_bench_mod
  implicit none
  integer, parameter :: NSHAPES = 10
  character(len=2) :: kinds(NSHAPES)
  integer :: ms(NSHAPES), ns(NSHAPES), ks(NSHAPES), iters(NSHAPES)
  integer :: s, it, m, n, k, lfsr
  real(8) :: t0, t1, dt, gflops, total
  real(4), allocatable :: a(:,:), b(:,:), c(:,:), cref(:,:), tmp(:)
  data kinds /'nn','nn','nn','nn','nn','nt','nt','tn','tn','tn'/
  data ms /384, 384, 384, 384, 384, 384, 384, 384, 384, 1024/
  data ns /1152, 1024, 384, 4096, 384, 384, 1152, 1152, 4096, 384/
  data ks /384, 384, 1024, 384, 384, 384, 384, 384, 384, 384/
  data iters /20, 20, 20, 10, 30, 30, 20, 20, 10, 20/

  lfsr = 12345
  total = 0.0d0
  do s = 1, NSHAPES
    m = ms(s); n = ns(s); k = ks(s)
    select case (kinds(s))
    case ('nn')
      allocate(a(m, k), b(k, n), c(m, n), cref(m, n))
    case ('nt')
      allocate(a(m, k), b(n, k), c(m, n), cref(m, n))
    case default
      allocate(a(k, m), b(k, n), c(m, n), cref(m, n))
    end select
    allocate(tmp(max(size(a), size(b))))
    call fill_rand(tmp(1:size(a)), lfsr); a = reshape(tmp(1:size(a)), shape(a))
    call fill_rand(tmp(1:size(b)), lfsr); b = reshape(tmp(1:size(b)), shape(b))
    deallocate(tmp)

    if (kinds(s) == 'nn') then
      call nn_dot(m, n, k, a, b, cref)
      c = matmul(a, b)
    else if (kinds(s) == 'nt') then
      call nt_loop(m, n, k, a, b, cref)
      call nt_loop(m, n, k, a, b, c)
    else
      call tn_loop(m, n, k, a, b, cref)
      call tn_loop(m, n, k, a, b, c)
    end if

    call cpu_time(t0)
    do it = 1, iters(s)
      if (kinds(s) == 'nn') then
        c = matmul(a, b)
      else if (kinds(s) == 'nt') then
        call nt_loop(m, n, k, a, b, c)
      else
        call tn_loop(m, n, k, a, b, c)
      end if
    end do
    call cpu_time(t1)
    dt = t1 - t0
    gflops = 2.0d0 * dble(m) * dble(n) * dble(k) * dble(iters(s)) / dt / 1.0d9
    total = total + gflops
    write(*, '(A,1X,A,1X,A,I4,A,I4,A,I4,A,I4,A,F8.2,A,F6.1,A,ES9.2)') &
      'fortran', kinds(s), 'm=', m, ' n=', n, ' k=', k, ' iters=', iters(s), &
      ' ms/it=', dt*1000.0d0/dble(iters(s)), ' GFLOPS=', gflops, ' diff=', &
      maxval(abs(c - cref))
    deallocate(a, b, c, cref)
  end do
  write(*, '(A,F6.1)') 'avg GFLOPS: ', total / dble(NSHAPES)
end program
