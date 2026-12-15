dnl Configury specific to the libfabric Amazon EFA provider

dnl Called to configure this provider
dnl
dnl Arguments:
dnl
dnl $1: action if configured successfully
dnl $2: action if not configured successfully
dnl
AC_DEFUN([FI_EFA_CONFIGURE],[
	dnl Determine if we can support the efa provider
	efa_happy=0
	efa_h_enable_poisoning=0

	AS_IF([test x"$enable_efa" != x"no"],
	      [FI_CHECK_PACKAGE([efa_ibverbs],
				[infiniband/verbs.h],
				[ibverbs],
				[ibv_open_device],
				[],
				[$efa_PREFIX],
				[$efa_LIBDIR],
				[FI_EFA_DOUBLE_CHECK_LIBIBVERBS],
				[efa_happy=0])
	      ])

	AC_ARG_ENABLE([efa-mem-poisoning],
		[AS_HELP_STRING([--enable-efa-mem-poisoning],
			[Enable EFA memory poisoning support for debugging @<:@default=no@:>@])
		],
		[efa_h_enable_poisoning=$enableval],
		[efa_h_enable_poisoning=no])
	AS_IF([test x"$efa_h_enable_poisoning" = x"yes"],
		[AC_DEFINE([ENABLE_EFA_POISONING], [1],
			[EFA memory poisoning support for debugging])],
		[])

	AC_ARG_ENABLE([efa-check-struct-ordering],
		[AS_HELP_STRING([--enable-efa-check-struct-ordering],
			[Enable compile time checks of the cache line layout of EFA structs @<:@default=no@:>@])
		],
		[efa_h_check_struct_ordering=$enableval],
		[efa_h_check_struct_ordering=no])
	AS_IF([test x"$enable_efa" != x"no" && test x"$efa_h_check_struct_ordering" = x"yes"],
		[AC_DEFINE([ENABLE_EFA_CHECK_STRUCT_ORDERING], [1],
			[Compile time checks of the cache line layout of EFA structs])],
		[])

	AC_MSG_CHECKING([for GCC])
	AS_IF([test x"$GCC" = x"yes"],
	      [AC_MSG_RESULT([yes])],
	      [AC_MSG_RESULT([no])
	       efa_happy=0])

	AS_IF([test x"$enable_efa" != x"no"], [
		efa_happy=1
		efadv_support_extended_cq=1

		FI_CHECK_PACKAGE([efadv],
			[infiniband/efadv.h],
			[efa],
			[efadv_query_ah],
			[-libverbs],
			[$efa_PREFIX],
			[$efa_LIBDIR],
			[],
			[
				efa_happy=0
				AC_MSG_WARN([The EFA provider requires rdma-core v31 or newer.])
			])

		AS_IF([test $ac_cv_sizeof_void_p -eq 4], [
			efa_happy=0
			AC_MSG_WARN([The EFA provider is not supported on 32-bit systems.])
		])

		dnl Check CPU architecture for EFA support
		AS_IF([test x$host_cpu != xx86_64 && test x$host_cpu != xaarch64], [
			efa_happy=0
			AC_MSG_WARN([The EFA provider is only supported on x86_64 and aarch64 systems])
		])
	])

	save_CPPFLAGS=$CPPFLAGS
	AS_IF([test -n "$efa_PREFIX"], [CPPFLAGS="$CPPFLAGS -I$efa_PREFIX/include"])

	dnl define these defaults for when efa_happy is 0
	have_rdma_size=0
	have_caps_rnr_retry=0
	have_caps_rdma_write=0
	have_caps_unsolicited_write_recv=0
	have_caps_cq_with_ext_mem_dmabuf=0
	have_ibv_is_fork_initialized=0
	efa_support_data_in_order_aligned_128_byte=0
	have_ibv_query_qp_data_in_order_device_only=0
	efadv_support_extended_cq=0
	have_efa_dmabuf_mr=0
	have_efadv_query_mr=0
	have_efadv_sl=0
	have_efadv_query_qp_wqs=0
	have_efadv_query_cq=0
	have_efadv_cq_attr_db=0
	have_efadv_wq_attr_caps=0
	have_efadv_wr_processing_hints=0
	have_ibv_create_comp_channel=0
	have_ibv_get_cq_event=0
	have_efadv_create_comp_cntr=0
	have_ibv_query_comp_cntr_caps=0
	have_efadv_create_mem_comp_action=0
	have_efadv_destroy_comp_action=0
	have_efadv_get_max_inline_data=0
	have_efadv_action_block_offset=0
	have_efadv_comp_action=0
	have_ibv_query_port_speed=0

	dnl $have_neuron is defined at top-level configure.ac
	AM_CONDITIONAL([HAVE_NEURON], [ test x"$have_neuron" = x1 ])

	AS_IF([test x"$efa_happy" = x"1"], [
		AC_CHECK_MEMBER(struct efadv_device_attr.max_rdma_size,
			[have_rdma_size=1],
			[have_rdma_size=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL(EFADV_DEVICE_ATTR_CAPS_RNR_RETRY,
			[have_caps_rnr_retry=1],
			[have_caps_rnr_retry=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL(EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE,
			[have_caps_rdma_write=1],
			[have_caps_rdma_write=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL(EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV,
			[have_caps_unsolicited_write_recv=1],
			[have_caps_unsolicited_write_recv=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL(EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF,
			[have_caps_cq_with_ext_mem_dmabuf=1],
			[have_caps_cq_with_ext_mem_dmabuf=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL([ibv_is_fork_initialized],
			[have_ibv_is_fork_initialized=1],
			[have_ibv_is_fork_initialized=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_DECL([IBV_QUERY_QP_DATA_IN_ORDER_ALIGNED_128_BYTES],
			[efa_support_data_in_order_aligned_128_byte=1],
			[efa_support_data_in_order_aligned_128_byte=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_DECL([IBV_QUERY_QP_DATA_IN_ORDER_DEVICE_ONLY],
			[have_ibv_query_qp_data_in_order_device_only=1],
			[have_ibv_query_qp_data_in_order_device_only=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_DECL([ibv_reg_dmabuf_mr],
			[have_efa_dmabuf_mr=1],
			[have_efa_dmabuf_mr=0],
			[[#include <infiniband/verbs.h>]])

		dnl Check for ibv_reg_dmabuf_mr() in libibverbs if built with synapseai support.
		AS_IF([test x"$have_synapseai" = x"1"],[
			AS_IF([test x"$have_efa_dmabuf_mr" = x"1"],
				[],
				[AC_MSG_ERROR(
					[ibv_reg_dmabuf_mr is required by synapseai but not available
					in the current rdma-core library. Please build libfabric with
					rdma-core >= v34.0])])
		])

		dnl For efadv_support_extended_cq, we check several things,
		dnl and if any of them fail, we disable CQ_EX
		efadv_support_extended_cq=1
		AC_CHECK_DECL([efadv_create_cq],
			[],
			[efadv_support_extended_cq=0],
			[[#include <infiniband/efadv.h>]])
		AC_CHECK_DECL([efadv_cq_from_ibv_cq_ex],
			[],
			[efadv_support_extended_cq=0],
			[[#include <infiniband/efadv.h>]])
		AC_CHECK_DECL([efadv_wc_read_sgid],
			[],
			[efadv_support_extended_cq=0],
			[[#include <infiniband/efadv.h>]])

		dnl For efadv_query_mr, we check several things,
		dnl and if any of them fail, we disable it
		have_efadv_query_mr=1
		AC_CHECK_DECL([efadv_query_mr],
			[],
			[have_efadv_query_mr=0],
			[[#include <infiniband/efadv.h>]])
		AC_CHECK_MEMBER([struct efadv_mr_attr.rdma_recv_ic_id],
			[],
			[have_efadv_query_mr=0],
			[[#include <infiniband/efadv.h>]])
		dnl there is more symbols in the enum, only check one of them
		AC_CHECK_DECL([EFADV_MR_ATTR_VALIDITY_RDMA_READ_IC_ID],
			[],
			[have_efadv_query_mr=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_MEMBER(struct efadv_qp_init_attr.sl,
			[have_efadv_sl=1],
			[have_efadv_sl=0],
			[[#include <infiniband/efadv.h>]])

		have_efadv_qp_from_ibv_qp_ex=0
		AC_CHECK_DECL([efadv_qp_from_ibv_qp_ex],
			[have_efadv_qp_from_ibv_qp_ex=1],
			[],
			[[#include <infiniband/efadv.h>]])

		have_efadv_qp_init_attr_wr_flags=0
		AC_CHECK_MEMBER(struct efadv_qp_init_attr.wr_flags,
			[have_efadv_qp_init_attr_wr_flags=1],
			[],
			[[#include <infiniband/efadv.h>]])

		have_efadv_wr_hint_burst_pps=0
		AC_CHECK_DECL([EFADV_WR_PROCESSING_HINT_BURST_PPS_SENSITIVE],
			[have_efadv_wr_hint_burst_pps=1],
			[],
			[[#include <infiniband/efadv.h>]])

		have_efadv_wr_set_processing_hints=0
		AC_CHECK_DECL([efadv_wr_set_processing_hints],
			[have_efadv_wr_set_processing_hints=1],
			[],
			[[#include <infiniband/efadv.h>]])

		AS_IF([test "$have_efadv_qp_from_ibv_qp_ex" = "1" -a \
			    "$have_efadv_qp_init_attr_wr_flags" = "1" -a \
			    "$have_efadv_wr_hint_burst_pps" = "1" -a \
			    "$have_efadv_wr_set_processing_hints" = "1"],
			[have_efadv_wr_processing_hints=1])

		have_efadv_query_qp_wqs=1
		AC_CHECK_DECL([efadv_query_qp_wqs],
			[],
			[have_efadv_query_qp_wqs=0],
			[[#include <infiniband/efadv.h>]])

		have_efadv_query_cq=1
		AC_CHECK_DECL([efadv_query_cq],
			[],
			[have_efadv_query_cq=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_MEMBER([struct efadv_cq_attr.doorbell],
			[have_efadv_cq_attr_db=1],
			[have_efadv_cq_attr_db=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_MEMBER([struct efadv_wq_attr.caps],
			[have_efadv_wq_attr_caps=1],
			[have_efadv_wq_attr_caps=0],
			[[#include <infiniband/efadv.h>]])

		dnl Check for CQ notification functions
		AC_CHECK_DECL([ibv_create_comp_channel],
			[have_ibv_create_comp_channel=1],
			[have_ibv_create_comp_channel=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_DECL([ibv_get_cq_event],
			[have_ibv_get_cq_event=1],
			[have_ibv_get_cq_event=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_DECL([efadv_create_comp_cntr],
			[have_efadv_create_comp_cntr=1],
			[have_efadv_create_comp_cntr=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL([efadv_create_mem_comp_action],
			[have_efadv_create_mem_comp_action=1],
			[have_efadv_create_mem_comp_action=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL([efadv_destroy_comp_action],
			[have_efadv_destroy_comp_action=1],
			[have_efadv_destroy_comp_action=0],
			[[#include <infiniband/efadv.h>]])

		dnl The direct data path writes the action block at the offset
		dnl efadv_query_qp_wqs reports, so the member is required.
		AC_CHECK_MEMBER(
			[struct efadv_wq_attr.comp_action_with_data_block_offset],
			[have_efadv_action_block_offset=1],
			[have_efadv_action_block_offset=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL([efadv_get_max_inline_data],
			[have_efadv_get_max_inline_data=1],
			[have_efadv_get_max_inline_data=0],
			[[#include <infiniband/efadv.h>]])

		AC_CHECK_DECL([ibv_query_comp_cntr_caps],
			[have_ibv_query_comp_cntr_caps=1],
			[have_ibv_query_comp_cntr_caps=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_DECL([ibv_query_port_speed],
			[have_ibv_query_port_speed=1],
			[have_ibv_query_port_speed=0],
			[[#include <infiniband/verbs.h>]])

		AC_CHECK_MEMBER([struct efadv_device_attr.inline_buf_size_ex],
			[have_inline_buf_size_ex=1],
			[have_inline_buf_size_ex=0],
			[[#include <infiniband/efadv.h>]])
	])

	AC_DEFINE_UNQUOTED([HAVE_RDMA_SIZE],
		[$have_rdma_size],
		[Indicates if efadv_device_attr has max_rdma_size])
	AC_DEFINE_UNQUOTED([HAVE_CAPS_RNR_RETRY],
		[$have_caps_rnr_retry],
		[Indicates if EFADV_DEVICE_ATTR_CAPS_RNR_RETRY is defined])
	AC_DEFINE_UNQUOTED([HAVE_CAPS_RDMA_WRITE],
		[$have_caps_rdma_write],
		[Indicates if EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE is defined])
	AC_DEFINE_UNQUOTED([HAVE_CAPS_UNSOLICITED_WRITE_RECV],
		[$have_caps_unsolicited_write_recv],
		[Indicates if EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV is defined])
	AC_DEFINE_UNQUOTED([HAVE_CAPS_CQ_WITH_EXT_MEM_DMABUF],
		[$have_caps_cq_with_ext_mem_dmabuf],
		[Indicates if EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF is defined])
	AC_DEFINE_UNQUOTED([HAVE_IBV_IS_FORK_INITIALIZED],
		[$have_ibv_is_fork_initialized],
		[Indicates if libibverbs has ibv_is_fork_initialized])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_CQ_EX],
		[$efadv_support_extended_cq],
		[Indicates EFA supports extensible CQ])
	AC_DEFINE_UNQUOTED([HAVE_EFA_DATA_IN_ORDER_ALIGNED_128_BYTES],
		[$efa_support_data_in_order_aligned_128_byte],
		[Indicates if EFA supports 128 bytes in-order in writing.])
	AC_DEFINE_UNQUOTED([HAVE_IBV_QUERY_QP_DATA_IN_ORDER_DEVICE_ONLY],
		[$have_ibv_query_qp_data_in_order_device_only],
		[Indicates if IBV_QUERY_QP_DATA_IN_ORDER_DEVICE_ONLY flag is available.])
	AC_DEFINE_UNQUOTED([HAVE_EFA_DMABUF_MR],
		[$have_efa_dmabuf_mr],
		[Indicates if ibv_reg_dmabuf_mr verbs is available])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_QUERY_MR],
		[$have_efadv_query_mr],
		[Indicates if efadv_query_mr verbs is available])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_SL],
		[$have_efadv_sl],
		[Indicates if efadv_qp_init_attr has sl])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_WR_PROCESSING_HINTS],
		[$have_efadv_wr_processing_hints],
		[Indicates if efadv_qp_from_ibv_qp_ex and WQE processing hint support is available])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_QUERY_QP_WQS],
		[$have_efadv_query_qp_wqs],
		[Indicates if efadv_query_qp_wqs is available])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_QUERY_CQ],
		[$have_efadv_query_cq],
		[Indicates if efadv_query_cq is available])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_CQ_ATTR_DB],
		[$have_efadv_cq_attr_db],
		[Indicates if efadv_cq_attr struct has doorbell field])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_WQ_ATTR_CAPS],
		[$have_efadv_wq_attr_caps],
		[Indicates if efadv_wq_attr struct has caps field])
	AC_DEFINE_UNQUOTED([HAVE_INLINE_BUF_SIZE_EX],
		[$have_inline_buf_size_ex],
		[Indicates if efadv_device_attr has inline_buf_size_ex field for wide WQE])
	AS_IF([test "$have_efadv_query_qp_wqs" = "1" -a "$have_efadv_query_cq" = "1"],
		[have_efa_data_path_direct=1],
		[have_efa_data_path_direct=0])
	AC_DEFINE_UNQUOTED([HAVE_EFA_DATA_PATH_DIRECT],
		[$have_efa_data_path_direct],
		[Indicates if data path direct is available (requires both QUERY_QP_WQS and QUERY_CQ)])
	AS_IF([test "$have_ibv_create_comp_channel" = "1" -a "$have_ibv_get_cq_event" = "1"],
		[have_efa_cq_notification=1],
		[have_efa_cq_notification=0])
	AC_DEFINE_UNQUOTED([HAVE_EFA_CQ_NOTIFICATION],
		[$have_efa_cq_notification],
		[Indicates if EFA supports CQ notification (requires ibv_create_comp_channel and ibv_get_cq_event)])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_CREATE_COMP_CNTR],
		[$have_efadv_create_comp_cntr],
		[Indicates if efadv_create_comp_cntr is available])
	AC_DEFINE_UNQUOTED([HAVE_IBV_QUERY_COMP_CNTR_CAPS],
		[$have_ibv_query_comp_cntr_caps],
		[Indicates if ibv_query_comp_cntr_caps is available])
	AC_DEFINE_UNQUOTED([HAVE_IBV_QUERY_PORT_SPEED],
		[$have_ibv_query_port_speed],
		[Indicates if ibv_query_port_speed is available])

	dnl Completion actions need the create/destroy verbs, the inline-size
	dnl query used to report the reduced inject size, and the queried
	dnl position of the action block in a WQE.
	AS_IF([test "$have_efadv_create_mem_comp_action" = "1" -a \
		    "$have_efadv_destroy_comp_action" = "1" -a \
		    "$have_efadv_get_max_inline_data" = "1" -a \
		    "$have_efadv_action_block_offset" = "1"],
		[have_efadv_comp_action=1],
		[have_efadv_comp_action=0])
	AC_DEFINE_UNQUOTED([HAVE_EFADV_COMP_ACTION],
		[$have_efadv_comp_action],
		[Indicates if EFA completion-action verbs are available])


	CPPFLAGS=$save_CPPFLAGS
	efa_CPPFLAGS="$efa_ibverbs_CPPFLAGS $efadv_CPPFLAGS"
	efa_LDFLAGS="$efa_ibverbs_LDFLAGS $efadv_LDFLAGS"
	efa_LIBS="$efa_ibverbs_LIBS $efadv_LIBS"

	dnl Add RPATH for custom efa_LIBDIR if specified
	AS_IF([test x"$efa_LIBDIR" != x""],
	[
		AC_MSG_NOTICE([Adding RUNPATH for EFA libraries: $efa_LIBDIR])
		efa_LDFLAGS+=" -L$efa_LIBDIR -Wl,--enable-new-dtags,-rpath,$efa_LIBDIR"
	])
	cmocka_rpath=""
	AC_ARG_ENABLE([efa-unit-test],
		[
			AS_HELP_STRING([--enable-efa-unit-test=CMOCKA_INSTALL_DIR],
				[Provide a path to the CMocka installation directory
				in order to enable EFA Unit Tests.])
		],
		[cmocka_dir=$enableval],
		[enable_efa_unit_test=no])

	AS_IF([test x"$enable_efa_unit_test" != xno ],
	[
		FI_CHECK_PACKAGE(cmocka,
			[cmocka.h],
			[cmocka],
			[_expect_any],
			[],
			[$cmocka_dir],
			[],
			[],
			[AC_MSG_ERROR([Cannot compile EFA unit tests without a valid Cmocka installation directory.])],
			[
				#include <stdarg.h>
				#include <stddef.h>
				#include <stdint.h>
				#include <setjmp.h>
			])
		cmocka_rpath+=" -R${cmocka_LDFLAGS:3} "
	])

	AC_SUBST(cmocka_rpath)

	AM_CONDITIONAL([HAVE_EFADV_CQ_EX], [ test $efadv_support_extended_cq = 1])
	AM_CONDITIONAL([HAVE_EFADV_QUERY_MR], [ test $have_efadv_query_mr = 1])
	AM_CONDITIONAL([HAVE_EFADV_QUERY_QP_WQS], [ test $have_efadv_query_qp_wqs = 1])
	AM_CONDITIONAL([HAVE_EFADV_QUERY_CQ], [ test $have_efadv_query_cq = 1])
	AM_CONDITIONAL([HAVE_EFADV_CREATE_COMP_CNTR], [ test $have_efadv_create_comp_cntr = 1])
	AM_CONDITIONAL([HAVE_EFA_DATA_IN_ORDER_ALIGNED_128_BYTES], [ test $efa_support_data_in_order_aligned_128_byte = 1])
	AM_CONDITIONAL([ENABLE_EFA_UNIT_TEST], [ test x"$enable_efa_unit_test" != xno])

	AC_ARG_ENABLE([efa-gtest],
		[
			AS_HELP_STRING([--enable-efa-gtest=GTEST_INSTALL_DIR],
				[Provide a path to the Google Test installation directory
				in order to enable EFA GTest/GMock Tests.])
		],
		[gtest_dir=$enableval],
		[enable_efa_gtest=no])

	AS_IF([test x"$enable_efa_gtest" != xno ],
	[
		efa_gtest=1
		AC_LANG_PUSH([C++])

		gtest_CPPFLAGS="-I$gtest_dir/include"
		gtest_LDFLAGS=""
		gtest_LIBS=""

		dnl Find the library directory (lib64 or lib)
		AS_IF([test -d "$gtest_dir/lib64"],
			[gtest_LDFLAGS="-L$gtest_dir/lib64"],
			[AS_IF([test -d "$gtest_dir/lib"],
				[gtest_LDFLAGS="-L$gtest_dir/lib"],
				[AC_MSG_ERROR([Cannot find lib or lib64 directory in $gtest_dir])])])

		dnl Check for gtest/gtest.h
		fi_check_gtest_save_CPPFLAGS="$CPPFLAGS"
		fi_check_gtest_save_LDFLAGS="$LDFLAGS"
		fi_check_gtest_save_LIBS="$LIBS"
		fi_check_gtest_save_CXXFLAGS="$CXXFLAGS"
		CXXFLAGS="$CXXFLAGS -std=c++17"
		CPPFLAGS="$CPPFLAGS $gtest_CPPFLAGS"
		LDFLAGS="$LDFLAGS $gtest_LDFLAGS"

		dnl Compile test for gtest and gmock headers
		AC_MSG_CHECKING([for gtest/gtest.h and gmock/gmock.h])
		AC_COMPILE_IFELSE(
			[AC_LANG_PROGRAM(
				[[#include <gtest/gtest.h>
				  #include <gmock/gmock.h>]],
				[[]])],
			[AC_MSG_RESULT([yes])],
			[AC_MSG_RESULT([no])
			 AC_MSG_ERROR([Cannot compile with gtest/gmock headers from $gtest_dir/include])])

		dnl Link test for gtest and gmock
		LIBS="$LIBS -lgmock -lgtest -lpthread"
		AC_MSG_CHECKING([whether we can link against gtest and gmock])
		AC_LINK_IFELSE(
			[AC_LANG_PROGRAM(
				[[#include <gtest/gtest.h>
				  #include <gmock/gmock.h>]],
				[[int argc = 0; char *argv[] = {nullptr}; testing::InitGoogleMock(&argc, argv);]])],
			[AC_MSG_RESULT([yes])
			 gtest_LIBS="-lgmock -lgtest -lpthread"],
			[AC_MSG_RESULT([no])
			 AC_MSG_ERROR([Cannot link against gtest/gmock in $gtest_dir])])

		CPPFLAGS="$fi_check_gtest_save_CPPFLAGS"
		LDFLAGS="$fi_check_gtest_save_LDFLAGS"
		LIBS="$fi_check_gtest_save_LIBS"
		CXXFLAGS="$fi_check_gtest_save_CXXFLAGS"

		AC_LANG_POP([C++])
	],
	[
		efa_gtest=0
	])

	AC_SUBST(gtest_CPPFLAGS)
	AC_SUBST(gtest_LDFLAGS)
	AC_SUBST(gtest_LIBS)
	AM_CONDITIONAL([ENABLE_EFA_GTEST], [ test x"$enable_efa_gtest" != xno])

	AS_IF([test x"$enable_efa_unit_test" != xno || test x"$enable_efa_gtest" != xno],
		[efa_unit_test=1], [efa_unit_test=0])
	AC_DEFINE_UNQUOTED([EFA_UNIT_TEST], [$efa_unit_test],
		[Expose EFA data-path static-inline ops as linkable stubs for unit tests])
	AM_CONDITIONAL([ENABLE_EFA_DATA_PATH_OPS_STUB], [test $efa_unit_test = 1])

	AC_SUBST(efa_CPPFLAGS)
	AC_SUBST(efa_LDFLAGS)
	AC_SUBST(efa_LIBS)
	AC_SUBST(cmocka_rpath)
])

dnl
dnl Per https://github.com/ofiwg/libfabric/issues/2070, it is possible
dnl that the AC_CHECK_LIB test for libibverbs is not sufficient --
dnl i.e., AC_CHECK_LIB may succeed, but then linking with libtool may
dnl fail.  This test therefore double checks that we can successfully
dnl use libtool to link against libibverbs.  NOTE: this test is
dnl contingent upon LT_OUTPUT having already been invoked (i.e., so that
dnl the libtool script exists).
dnl
AC_DEFUN([FI_EFA_DOUBLE_CHECK_LIBIBVERBS],[
	AC_MSG_CHECKING(if libibverbs is linkable by libtool)
	file=conftemp.$$.c
	rm -f $file conftemp
	cat > $file <<-EOF
char ibv_open_device ();
int main ()
{ return ibv_open_device (); }
EOF

	cmd="./libtool --mode=link --tag=CC $CC $CPPFLAGS $CFLAGS $file -o conftemp $LDFLAGS -libverbs"
	echo "configure:$LINENO: $cmd" >> config.log 2>&1
	eval $cmd >> config.log 2>&1
	status=$?
	AS_IF([test $status -eq 0 && test -x conftemp],
		[AC_MSG_RESULT(yes)
		efa_happy=1],
		[AC_MSG_RESULT(no)
		echo "configure: failed program was" >> config.log
		cat $file >> config.log
		efa_happy=0])

	rm -f $file conftemp
])
