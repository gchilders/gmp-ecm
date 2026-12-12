## Process this file with automake to produce Makefile.in

ACLOCAL_AMFLAGS = -I m4
AUTOMAKE_OPTIONS = subdir-objects

# to disable valgrind during make distcheck
AM_DISTCHECK_CONFIGURE_FLAGS ?= \
  --disable-valgrind-tests

@COV_FRAG@

# to not install libecm.la, we could write noinst_LTLIBRARIES instead of
# lib_LTLIBRARIES below, however then libecm.a is not installed either
# (see http://www.gnu.org/software/automake/manual/html_node/Libtool-Convenience-Libraries.html)
lib_LTLIBRARIES = libecm.la

EXTRA_PROGRAMS = rho

# If we want assembly mulredc code, recurse into the right subdirectory
# and set up variables to include the mulredc library from that subdir
if ENABLE_ASM_REDC
  SUBDIRS = $(ASMPATH)
  MULREDCINCPATH = -I$(srcdir)/$(ASMPATH)
  MULREDCLIBRARY = $(builddir)/$(ASMPATH)/libmulredc.la

  # Add a tuning and testing program for the mulredc code
  EXTRA_PROGRAMS += bench_mulredc test_mulredc
  CLEANFILES = bench_mulredc test_mulredc
  bench_mulredc_CPPFLAGS = $(MULREDCINCPATH)
  bench_mulredc_LDADD = $(MULREDCLIBRARY) $(GMPLIB)
  test_mulredc_CPPFLAGS = $(MULREDCINCPATH)
  test_mulredc_LDADD = $(MULREDCLIBRARY) $(GMPLIB)
else
  # Add a tuning program for the mulredc code
  EXTRA_PROGRAMS += bench_mulredc
  CLEANFILES = bench_mulredc
  bench_mulredc_LDADD = $(GMPLIB)
endif

libecm_la_SOURCES = ecm.c ecm2.c pm1.c pp1.c getprime_r.c listz.c lucas.c \
		   stage2.c mpmod.c mul_lo.c polyeval.c median.c \
		   schoen_strass.c ks-multiply.c rho.c bestd.c auxlib.c \
		   random.c factor.c sp.c spv.c spm.c mpzspm.c mpzspv.c \
		   ntt_gfp.c ecm_ntt.c pm1fs2.c sets_long.c \
		   auxarith.c batch.c parametrizations.c cudawrapper.c \
		   aprtcle/mpz_aprcl.c addlaws.c torsions.c eds2.c
# -param 4 (twisted Edwards curves): construction, GMP reference stage 1
libecm_la_SOURCES += edwards.c
# Link the asm redc code (if we use it) into libecm.la
libecm_la_CPPFLAGS = $(MULREDCINCPATH)
libecm_la_CFLAGS = $(OPENMP_CFLAGS) -g -lpthread
# www.gnu.org/software/libtool/manual/html_node/Updating-version-info.html
# If any interfaces have been added, removed, or changed since the last
# update, increment current, and set revision to 0.  2:0:0: ecm_params
# gained the eds field and ecm() its eds argument (EDS-BGS stage 2).
libecm_la_LDFLAGS = $(LIBECM_LDFLAGS) -version-info 2:0:0 -g
libecm_la_LIBADD = $(MULREDCLIBRARY)
if WANT_GPU 
  libecm_la_SOURCES += cudacommon.cu
  libecm_la_SOURCES += gpu_stage1.cu gpu_edw.cu
  libecm_la_SOURCES += gpu_stage2.cu gpu_ntt.cu gpu_kernels.cu \
                       gpu_rns.cu gpu_polyalg.cu gpu_roots.cu gpu_roots_solo.cu \
                       gpu_roots_solo1.cu gpu_roots_solo2.cu gpu_roots_solo3.cu \
                       gpu_roots_solo4.cu gpu_roots_team.cu gpu_s2poly.cu gpu_eds.cu \
                       gpu_kset_00.cu gpu_kset_01.cu gpu_kset_02.cu gpu_kset_03.cu gpu_kset_04.cu gpu_kset_05.cu gpu_kset_06.cu gpu_kset_07.cu gpu_kset_08.cu gpu_kset_09.cu gpu_kset_10.cu gpu_kset_11.cu gpu_kset_12.cu gpu_kset_13.cu gpu_kset_14.cu gpu_kset_15.cu gpu_kset_16.cu gpu_kset_17.cu gpu_kset_18.cu gpu_kset_19.cu gpu_kset_20.cu gpu_kset_21.cu
  libecm_la_LIBADD += $(CUDALIB)
  libecm_la_LDFLAGS += $(CUDALDFLAGS)
  ecm_LDFLAGS = $(CUDARPATH)
endif
libecm_la_LIBADD += $(GMPLIB)

bin_PROGRAMS = ecm
noinst_PROGRAMS = tune ecmfactor bench_mulredc aprcl LucasChainGen
# unit tests of the EDS-BGS stage 2 (eds2.c is included by test_eds.c)
test_eds_SOURCES = test_eds.c
test_eds_CPPFLAGS = $(MULREDCINCPATH)
test_eds_LDADD = libecm.la $(GMPLIB) -lm
# Most binaries want to link libecm.la, and the ones which don't will
# have their own _LDADD which overrides the default LDADD here
LDADD = libecm.la $(GMPLIB)

ecm_CPPFLAGS = -DOUTSIDE_LIBECM
ecm_CFLAGS = $(OPENMP_CFLAGS) -g
ecm_SOURCES = auxi.c candi.c eval.c main.c resume.c addlaws.c torsions.c \
              getprime_r.c champions.h aprtcle/mpz_aprcl.c memusage.c

tune_SOURCES = mpmod.c tune.c mul_lo.c listz.c auxlib.c ks-multiply.c \
               schoen_strass.c polyeval.c median.c ecm_ntt.c \
	       ntt_gfp.c mpzspv.c mpzspm.c sp.c spv.c spm.c auxarith.c
tune_CPPFLAGS = -DTUNE $(MULREDCINCPATH)
tune_CFLAGS = -lpthread
tune_LDADD = $(MULREDCLIBRARY) $(GMPLIB)

ecmfactor_CFLAGS = $(OPENMP_CFLAGS) -lpthread

# multiecm_CPPFLAGS = -DOUTSIDE_LIBECM
# multiecm_SOURCES = auxi.c candi.c eval.c random.c multiecm.c \
#               resume.c getprime_r.c addlaws.c torsions.c aprtcle/mpz_aprcl.c
# multiecm_CFLAGS = $(OPENMP_CFLAGS)

aprcl_CFLAGS = -Wall
aprcl_SOURCES = aprtcle/mpz_aprcl.c aprtcle/aprcl.c
aprcl_LDADD = $(GMPLIB)

LucasChainGen_CFLAGS = -ansi -lpthread
LucasChainGen_SOURCES = LucasChainGenerator/src/LucasChainGen.c
LucasChainGen_LDADD =

rho_SOURCES = rho.c
rho_CPPFLAGS = -DTESTDRIVE
rho_LDADD = -lprimesieve -lgsl $(GMPLIB)

if WITH_GWNUM
#
  libecm_la_SOURCES += Fgw.c gw_ecmstag1.c
  LIBS += -ldl
#
endif

include_HEADERS = ecm.h
noinst_HEADERS = basicdefs.h ecm-impl.h ecm-gmp.h ecm-ecm.h sp.h longlong.h \
                 ecm-params.h mpmod.h ecm-gpu.h torsions.h \
                 cudacommon.h gpu_stage1.h gpu_stage2.h gpu_mont.cuh gpu_common.cuh \
                 gpu_kernels.h gpu_kset.cuh gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh \
                 gpu_edw.h gpu_edw_kernel.cuh gpu_sp.cuh \
                 gpu_ntt.h gpu_ntt.cuh gpu_nmul.cuh \
                 gpu_rns.h gpu_polyalg.h gpu_roots.h gpu_roots_sb.cuh \
                 gpu_roots_solo.cuh gpu_roots_team.cuh gpu_s2poly.h gpu_eds.h \
                 addlaws.h getprime_r.h ecm_int.h \
                 aprtcle/mpz_aprcl.h aprtcle/jacobi_sum.h

EXTRA_DIST = test.pm1 test.pp1 test.ecm README.lib INSTALL-ecm ecm.xml  \
             x86/params.h ia64/params.h arm/params.h    \
             powerpc64/params.h powerpc32/params.h sparc64/params.h     \
             hppa/params.h mips/params.h x86_64/params.h         \
             generic/params.h testlong.pp1 testlong.pm1 testlong.ecm \
             test.gwnum INSTALL-gwnum \
             getprime_r.h gpu_stage1.cu gpu_stage2.cu \
             test.gpuecm README.gpu c155 \
             test_dummy.save test_prime95.save M877.save \
	     M997.save test_Z2102.n LucasChainGenerator/README \
             LucasChainGenerator/src/LucasChainGen.h \
             LucasChainGenerator/src/LCG_macros.h

DIST_SUBDIRS = x86_64 powerpc64 aprtcle

DISTCLEANFILES = config.m4 LCG.log Lchain_codes.dat

if WANT_GPU
# Developer option, for fast iteration on the GPU kernels; never set by
# default, and a default build is unaffected by it.  The kernel sets
# gpu_kset_NN.cu take most of the build time.  "make GPU_KSETS='NN NN ...'"
# compiles only the listed sets, the others as empty stubs (their shapes
# are then never offered by the planner; inputs needing only them fail or
# use another shape).  "make GPU_KSETS=dev" keeps the sets used by
# 200-1000 bit inputs (solo L 1..32, distributed/wide L 1..16): 00-05 and
# 14-21.  Each set records how it was built in gpu_kset_NN.kmode, so going
# back to a plain "make" rebuilds exactly the stubbed sets.
# Adding -DGPU_NO_EDW to NVCCFLAGS leaves the Edwards stage-1 kernels
# (gpu_edw_kernel.cuh) out of every set; gpu_edw_max_bits () is then 0.
# -DGPU_NO_EDW_SP leaves out only their special-form variants (inputs
# dividing 2^n -/+ 1, gpu_sp.cuh; four per solo L): such inputs then run
# the generic Edwards kernels.
GPU_KSETS =
GPU_KSETS_DEV = 00 01 02 03 04 05 14 15 16 17 18 19 20 21
GPU_KSET_MODES = gpu_kset_00.kmode gpu_kset_01.kmode gpu_kset_02.kmode \
  gpu_kset_03.kmode gpu_kset_04.kmode gpu_kset_05.kmode gpu_kset_06.kmode \
  gpu_kset_07.kmode gpu_kset_08.kmode gpu_kset_09.kmode gpu_kset_10.kmode \
  gpu_kset_11.kmode gpu_kset_12.kmode gpu_kset_13.kmode gpu_kset_14.kmode \
  gpu_kset_15.kmode gpu_kset_16.kmode gpu_kset_17.kmode gpu_kset_18.kmode \
  gpu_kset_19.kmode gpu_kset_20.kmode gpu_kset_21.kmode
CLEANFILES += $(GPU_KSET_MODES)

$(GPU_KSET_MODES): gpu_kset_modes_force
		@n=`echo $@ | sed 's/^gpu_kset_\(..\)\.kmode$$/\1/'`; m=full; \
		l="$(GPU_KSETS)"; test "$$l" = dev && l="$(GPU_KSETS_DEV)"; \
		if test -n "$$l"; then \
		  case " $$l " in *" $$n "*) ;; *) m=stub;; esac; \
		fi; \
		if test "`cat $@ 2>/dev/null`" != "$$m"; then echo $$m > $@; fi
gpu_kset_modes_force:
.PHONY: gpu_kset_modes_force

.cu.lo:
		@stub=; if test -f $*.kmode && test "`cat $*.kmode`" = stub; then \
		  echo "GPU_KSETS: $* built as a stub"; stub=-DGPU_KSET_STUB; fi; \
		echo "$(LIBTOOL) --tag=CC --mode=compile $(NVCC) --compile $(NVCCFLAGS) $$stub --compiler-options -fPIC $(CPPFLAGS) -o $@ $< -static"; \
		$(LIBTOOL) --tag=CC --mode=compile $(NVCC) --compile $(NVCCFLAGS) $$stub --compiler-options -fPIC $(CPPFLAGS) -o $@ $< -static

cudacommon.lo: cudacommon.h ecm-gpu.h ecm-ecm.h
gpu_stage1.lo: gpu_stage1.h gpu_kernels.h gpu_ntt.h gpu_common.cuh cudacommon.h ecm.h ecm-gpu.h
gpu_ntt.lo: gpu_ntt.h gpu_ntt.cuh gpu_common.cuh cudacommon.h
gpu_stage2.lo: gpu_stage1.h gpu_stage2.h gpu_kernels.h gpu_ntt.h gpu_stage2_kernel.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h ecm.h ecm-gpu.h getprime_r.h
gpu_kernels.lo: gpu_kernels.h gpu_common.cuh
gpu_edw.lo: gpu_edw.h gpu_kernels.h gpu_sp.cuh gpu_common.cuh cudacommon.h ecm.h ecm-gpu.h
gpu_rns.lo: gpu_rns.h cudacommon.h
gpu_polyalg.lo: gpu_polyalg.h gpu_rns.h cudacommon.h
gpu_roots.lo: gpu_roots.h gpu_roots_sb.cuh gpu_roots_team.cuh gpu_mont.cuh gpu_nmul.cuh gpu_common.cuh cudacommon.h
gpu_roots_solo.lo: gpu_roots_sb.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_roots_solo1.lo: gpu_roots_solo.cuh gpu_roots_team.cuh gpu_roots_sb.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_roots_solo2.lo: gpu_roots_solo.cuh gpu_roots_team.cuh gpu_roots_sb.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_roots_solo3.lo: gpu_roots_solo.cuh gpu_roots_team.cuh gpu_roots_sb.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_roots_solo4.lo: gpu_roots_solo.cuh gpu_roots_team.cuh gpu_roots_sb.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_roots_team.lo: gpu_roots_team.cuh gpu_roots_sb.cuh gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_eds.lo: gpu_eds.h gpu_rns.h gpu_mont.cuh gpu_common.cuh cudacommon.h
gpu_s2poly.lo: gpu_s2poly.h gpu_rns.h gpu_polyalg.h gpu_roots.h gpu_common.cuh cudacommon.h ecm.h ecm-gpu.h
gpu_kset_00.lo: gpu_kset.cuh gpu_kset_00.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_01.lo: gpu_kset.cuh gpu_kset_01.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_02.lo: gpu_kset.cuh gpu_kset_02.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_03.lo: gpu_kset.cuh gpu_kset_03.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_04.lo: gpu_kset.cuh gpu_kset_04.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_05.lo: gpu_kset.cuh gpu_kset_05.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_06.lo: gpu_kset.cuh gpu_kset_06.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_07.lo: gpu_kset.cuh gpu_kset_07.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_08.lo: gpu_kset.cuh gpu_kset_08.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_09.lo: gpu_kset.cuh gpu_kset_09.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_10.lo: gpu_kset.cuh gpu_kset_10.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_11.lo: gpu_kset.cuh gpu_kset_11.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_12.lo: gpu_kset.cuh gpu_kset_12.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_13.lo: gpu_kset.cuh gpu_kset_13.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_14.lo: gpu_kset.cuh gpu_kset_14.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_15.lo: gpu_kset.cuh gpu_kset_15.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_16.lo: gpu_kset.cuh gpu_kset_16.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_17.lo: gpu_kset.cuh gpu_kset_17.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_18.lo: gpu_kset.cuh gpu_kset_18.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_19.lo: gpu_kset.cuh gpu_kset_19.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_20.lo: gpu_kset.cuh gpu_kset_20.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
gpu_kset_21.lo: gpu_kset.cuh gpu_kset_21.kmode gpu_kernels.h gpu_stage1_kernel.cuh gpu_stage2_kernel.cuh gpu_edw_kernel.cuh gpu_sp.cuh gpu_edw.h gpu_mont.cuh gpu_common.cuh
endif

ecm-params:	bench_mulredc$(EXEEXT) tune$(EXEEXT)
		@echo Optimising parameters for your system, please be patient.
		test -z "ecm-params.h" || rm -f ecm-params.h
		./bench_mulredc > ecm-params.h
		./tune >> ecm-params.h

check_PROGRAMS = ecm$(EXEEXT) test_eds$(EXEEXT)

dist_check_SCRIPTS = test.pp1 test.pm1 test.ecm test.ecmfactor test.eds
if WANT_GPU
dist_check_SCRIPTS += test.gpuecm
endif
if WITH_GWNUM
dist_check_SCRIPTS += test.gwnum
endif

TESTS = $(dist_check_SCRIPTS)
TESTS_ENVIRONMENT = $(VALGRIND)

# see https://www.gnu.org/software/automake/manual/html_node/Scripts_002dbased-Testsuites.html
# this is only needed for "make longcheck" below
export GMPECM_DATADIR = $(srcdir)

longcheck: ecm$(EXEEXT)
	$(srcdir)/test.pp1 "$(VALGRIND) ./ecm$(EXEEXT)"
	$(srcdir)/test.pp1 "$(VALGRIND) ./ecm$(EXEEXT) -no-ntt"
	$(srcdir)/test.pp1 "$(VALGRIND) ./ecm$(EXEEXT) -modmuln"
	$(srcdir)/test.pp1 "$(VALGRIND) ./ecm$(EXEEXT) -redc"
	$(srcdir)/test.pp1 "$(VALGRIND) ./ecm$(EXEEXT) -mpzmod"
	$(srcdir)/test.pm1 "$(VALGRIND) ./ecm$(EXEEXT)"
	$(srcdir)/test.pm1 "$(VALGRIND) ./ecm$(EXEEXT) -no-ntt"
	$(srcdir)/test.pm1 "$(VALGRIND) ./ecm$(EXEEXT) -modmuln"
	$(srcdir)/test.pm1 "$(VALGRIND) ./ecm$(EXEEXT) -redc"
	$(srcdir)/test.pm1 "$(VALGRIND) ./ecm$(EXEEXT) -mpzmod"
	$(srcdir)/test.ecm "$(VALGRIND) ./ecm$(EXEEXT)"
	$(srcdir)/test.ecm "$(VALGRIND) ./ecm$(EXEEXT) -no-ntt"
	$(srcdir)/test.ecm "$(VALGRIND) ./ecm$(EXEEXT) -modmuln"
	$(srcdir)/test.ecm "$(VALGRIND) ./ecm$(EXEEXT) -redc"
	$(srcdir)/test.ecm "$(VALGRIND) ./ecm$(EXEEXT) -mpzmod"
	$(srcdir)/test.ecm "$(VALGRIND) ./ecm$(EXEEXT) -treefile tree"
if WANT_GPU
	$(srcdir)/test.gpuecm "$(VALGRIND) ./ecm$(EXEEXT)"
endif
if WITH_GWNUM
	$(srcdir)/test.gwnum "$(VALGRIND) ./ecm$(EXEEXT)"
endif
	$(srcdir)/testlong.pp1 "$(VALGRIND) ./ecm$(EXEEXT)"
	$(srcdir)/testlong.pm1 "$(VALGRIND) ./ecm$(EXEEXT)"
	$(srcdir)/testlong.ecm "$(VALGRIND) ./ecm$(EXEEXT)"

## to be sure ecm.1 is considered as source
## (cf section "Man pages" in the automake manual)
dist_man_MANS = ecm.1

## If ./configure found xsltproc and docbook.xsl, add a rule for building
## the manpage. If they were not found, this rule is omitted and make will
## never try to rebuild the man page, which would result in an error anyway.
if MAKE_MANPAGE
ecm.1: $(srcdir)/ecm.xml
	xsltproc -o ecm.1 $(XSLDIR)/manpages/docbook.xsl $(srcdir)/ecm.xml
endif
