/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */
#include "efa_unit_tests.h"
#include "efa_cntr.h"
#include "efa_hw_cntr.h"
#include "proto/efa_proto_cntr.h"

/**
 * @brief get the length of the ibv_cq_poll_list for a given efa_cntr (efa-direct)
 *
 * @param cntr_fid cntr fid
 * @return int the length of the ibv_cq_poll_list
 */
static
int test_efa_cntr_get_ibv_cq_poll_list_length(struct fid_cntr *cntr_fid)
{
	int i = 0;
	struct dlist_entry *item;
	struct efa_cntr *cntr;

	cntr = container_of(cntr_fid, struct efa_cntr, util_cntr.cntr_fid.fid);
	dlist_foreach(&cntr->ibv_cq_poll_list, item) {
		i++;
	}

	return i;
}



/**
 * @brief Check the length of ibv_cq_poll_list in cntr when 1 cq is bind to 1 ep
 * as both tx/rx cq. (efa-direct)
 *
 * @param state struct efa_resource that is managed by the framework
 */
void test_efa_cntr_ibv_cq_poll_list_same_tx_rx_cq_single_ep(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr;
	struct fi_cntr_attr cntr_attr = {0};

	efa_unit_test_resource_construct_ep_not_enabled(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	/* TODO: expand this test to all flags */
	assert_int_equal(fi_ep_bind(resource->ep, &cntr->fid, FI_TRANSMIT), 0);

	assert_int_equal(fi_enable(resource->ep), 0);

	/* efa_unit_test_resource_construct binds single OFI CQ as both tx/rx cq of ep */
	assert_int_equal(test_efa_cntr_get_ibv_cq_poll_list_length(cntr), 1);

	/* ep must be closed before cq/av/eq... */
	fi_close(&resource->ep->fid);
	resource->ep = NULL;

	fi_close(&cntr->fid);
}

void test_efa_proto_cntr_ibv_cq_poll_list_same_tx_rx_cq_single_ep(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr;
	struct fi_cntr_attr cntr_attr = {0};

	efa_unit_test_resource_construct_ep_not_enabled(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	/* TODO: expand this test to all flags */
	assert_int_equal(fi_ep_bind(resource->ep, &cntr->fid, FI_TRANSMIT), 0);

	assert_int_equal(fi_enable(resource->ep), 0);

	/* efa_unit_test_resource_construct binds single OFI CQ as both tx/rx cq of ep */
	assert_int_equal(efa_unit_test_get_dlist_length(
		&container_of(cntr, struct efa_proto_cntr, efa_cntr.util_cntr.cntr_fid)->efa_cntr.ibv_cq_poll_list), 1);

	/* ep must be closed before cq/av/eq... */
	fi_close(&resource->ep->fid);
	resource->ep = NULL;

	fi_close(&cntr->fid);
}

/**
 * @brief Check the length of ibv_cq_poll_list in cntr when separate tx/rx cq is bind to 1 ep.
 * (efa-direct)
 *
 * @param state struct efa_resource that is managed by the framework
 */
void test_efa_cntr_ibv_cq_poll_list_separate_tx_rx_cq_single_ep(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cq *txcq, *rxcq;
	struct fi_cq_attr cq_attr = {0};
	struct fid_cntr *cntr;
	struct fi_cntr_attr cntr_attr = {0};

	efa_unit_test_resource_construct_no_cq_and_ep_not_enabled(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	assert_int_equal(fi_cq_open(resource->domain, &cq_attr, &txcq, NULL), 0);

	assert_int_equal(fi_ep_bind(resource->ep, &txcq->fid, FI_SEND), 0);

	assert_int_equal(fi_cq_open(resource->domain, &cq_attr, &rxcq, NULL), 0);

	assert_int_equal(fi_ep_bind(resource->ep, &rxcq->fid, FI_RECV), 0);

	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	/* TODO: expand this test to all flags */
	assert_int_equal(fi_ep_bind(resource->ep, &cntr->fid, FI_TRANSMIT), 0);

	assert_int_equal(fi_enable(resource->ep), 0);

	assert_int_equal(test_efa_cntr_get_ibv_cq_poll_list_length(cntr), 2);

	/* ep must be closed before cq/av/eq... */
	fi_close(&resource->ep->fid);
	resource->ep = NULL;
	fi_close(&txcq->fid);
	fi_close(&rxcq->fid);
	fi_close(&cntr->fid);
}

void test_efa_proto_cntr_ibv_cq_poll_list_separate_tx_rx_cq_single_ep(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cq *txcq, *rxcq;
	struct fi_cq_attr cq_attr = {0};
	struct fid_cntr *cntr;
	struct fi_cntr_attr cntr_attr = {0};

	efa_unit_test_resource_construct_no_cq_and_ep_not_enabled(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	assert_int_equal(fi_cq_open(resource->domain, &cq_attr, &txcq, NULL), 0);

	assert_int_equal(fi_ep_bind(resource->ep, &txcq->fid, FI_SEND), 0);

	assert_int_equal(fi_cq_open(resource->domain, &cq_attr, &rxcq, NULL), 0);

	assert_int_equal(fi_ep_bind(resource->ep, &rxcq->fid, FI_RECV), 0);

	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	/* TODO: expand this test to all flags */
	assert_int_equal(fi_ep_bind(resource->ep, &cntr->fid, FI_TRANSMIT), 0);

	assert_int_equal(fi_enable(resource->ep), 0);

	assert_int_equal(efa_unit_test_get_dlist_length(
		&container_of(cntr, struct efa_proto_cntr, efa_cntr.util_cntr.cntr_fid)->efa_cntr.ibv_cq_poll_list), 2);

	/* ep must be closed before cq/av/eq... */
	fi_close(&resource->ep->fid);
	resource->ep = NULL;
	fi_close(&txcq->fid);
	fi_close(&rxcq->fid);
	fi_close(&cntr->fid);
}

void test_efa_proto_cntr_post_initial_rx_pkts(void **state)
{
	struct efa_resource *resource = *state;
	struct efa_proto_ep *efa_proto_ep;
	struct fid_cntr *cntr;
	struct fi_cntr_attr cntr_attr = {0};
	struct efa_proto_cntr *efa_proto_cntr;
	uint64_t cnt;

	efa_unit_test_resource_construct_ep_not_enabled(resource, FI_EP_RDM, EFA_FABRIC_NAME);
	efa_proto_ep = container_of(resource->ep, struct efa_proto_ep, base_ep.util_ep.ep_fid);

	/* At this time, rx pkts are not growed and posted */
	assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post, 0);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_posted, 0);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_held, 0);

	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	/* TODO: expand this test to all flags */
	assert_int_equal(fi_ep_bind(resource->ep, &cntr->fid, FI_TRANSMIT), 0);

	assert_int_equal(fi_enable(resource->ep), 0);

	efa_proto_cntr = container_of(cntr, struct efa_proto_cntr, efa_cntr.util_cntr.cntr_fid);

	/* cntr read need to scan the ep list since a ep is bind */
	assert_true(efa_proto_cntr->need_to_scan_ep_list);

	cnt = fi_cntr_read(cntr);
	/* No completion should be read */
	assert_int_equal(cnt, 0);

	/* At this time, rx pool size number of rx pkts are posted */
	assert_int_equal(efa_proto_ep->efa_rx_pkts_posted, efa_base_ep_get_rx_pool_size(&efa_proto_ep->base_ep));
	assert_int_equal(efa_proto_ep->efa_rx_pkts_to_post, 0);
	assert_int_equal(efa_proto_ep->efa_rx_pkts_held, 0);

	/* scan is done */
	assert_false(efa_proto_cntr->need_to_scan_ep_list);
	/* ep must be closed before cq/av/eq... */
	fi_close(&resource->ep->fid);
	resource->ep = NULL;

	fi_close(&cntr->fid);
}

void test_efa_proto_cntr_read_before_ep_enable(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr;
	struct fi_cntr_attr cntr_attr = {0};
	uint64_t cnt;

	efa_unit_test_resource_construct_ep_not_enabled(resource, FI_EP_RDM, EFA_FABRIC_NAME);

	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	assert_int_equal(fi_ep_bind(resource->ep, &cntr->fid, FI_TRANSMIT), 0);

	cnt = fi_cntr_read(cntr);
	/* No completion should be read */
	assert_int_equal(cnt, 0);

	/* ep must be closed before cq/av/eq... */
	assert_int_equal(fi_close(&resource->ep->fid), 0);
	resource->ep = NULL;

	assert_int_equal(fi_close(&cntr->fid), 0);
}


void test_efa_cntr_wait_times_out_after_timeout(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_cntr_attr cntr_attr = {.wait_obj = FI_WAIT_UNSPEC};
	struct fid_cntr *cntr;
	uint64_t start;

	efa_env.use_hw_cntr = 0;
	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);
	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr, NULL), 0);

	start = ofi_gettime_ms();
	assert_int_equal(fi_cntr_wait(cntr, 10, 100), -FI_ETIMEDOUT);
	assert_true(ofi_gettime_ms() - start >= 100);

	fi_close(&cntr->fid);
}

#if HAVE_EFADV_CREATE_COMP_CNTR
/**
 * @brief Test efa_hw_cntr_open returns -FI_EOPNOTSUPP for FI_CNTR_EVENTS_BYTES
 * when efadv_create_comp_cntr does not support IBV_COMP_CNTR_TYPE_BYTES.
 */
void test_efa_hw_cntr_open_unsupported_type_bytes(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_cntr_attr attr = {0};
	struct efadv_comp_cntr_init_attr cc_attr = {0};
	struct efa_cntr *cntr;
	struct fid_cntr *cntr_fid = NULL;
	struct efa_domain *efa_domain;

	efa_env.use_hw_cntr = 1;
	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	efa_domain = container_of(resource->domain, struct efa_domain,
				  util_domain.domain_fid);
	efa_unit_test_set_hw_cntr_max_values(efa_domain);
	g_efa_unit_test_mocks.efadv_create_comp_cntr =
		efa_mock_efadv_create_comp_cntr_return_null_enotsup;

	cntr = calloc(1, sizeof(*cntr));
	assert_non_null(cntr);

	attr.events = FI_CNTR_EVENTS_BYTES;
	assert_int_equal(efa_hw_cntr_open(resource->domain, &attr, cntr, &cntr_fid, NULL, &cc_attr),
			 -ENOTSUP);
	assert_null(cntr_fid);
	free(cntr);
}

/**
 * @brief Test efa_hw_cntr_open rejects when max_cntr_value exceeds hw limit
 */
void test_efa_hw_cntr_open_max_cntr_value_exceeded(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_cntr_attr attr = {0};
	struct efadv_comp_cntr_init_attr cc_attr = {0};
	struct efa_cntr *cntr;
	struct fid_cntr *cntr_fid = NULL;
	struct efa_domain *efa_domain;

	efa_env.use_hw_cntr = 1;
	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	efa_domain = container_of(resource->domain, struct efa_domain,
				  util_domain.domain_fid);
	efa_domain->device->comp_count_max_value = EFA_HW_CNTR_MAX_VALUE;
	efa_domain->info->domain_attr->max_cntr_value = UINT64_MAX;

	cntr = calloc(1, sizeof(*cntr));
	assert_non_null(cntr);

	attr.events = FI_CNTR_EVENTS_COMP;
	assert_int_equal(efa_hw_cntr_open(resource->domain, &attr, cntr, &cntr_fid, NULL, &cc_attr),
			 -FI_EOPNOTSUPP);
	free(cntr);
}

/**
 * @brief Test efa_hw_cntr_open returns error when efadv_create_comp_cntr fails
 */
void test_efa_hw_cntr_open_ibv_fail(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_cntr_attr attr = {0};
	struct efa_cntr *cntr;
	struct fid_cntr *cntr_fid = NULL;
	struct efa_domain *efa_domain;

	efa_env.use_hw_cntr = 1;
	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	efa_domain = container_of(resource->domain, struct efa_domain,
				  util_domain.domain_fid);
	efa_unit_test_set_hw_cntr_max_values(efa_domain);
	g_efa_unit_test_mocks.efadv_create_comp_cntr =
		efa_mock_efadv_create_comp_cntr_return_null_enotsup;

	cntr = calloc(1, sizeof(*cntr));
	assert_non_null(cntr);

	attr.events = FI_CNTR_EVENTS_COMP;
	assert_int_equal(efa_hw_cntr_open(resource->domain, &attr, cntr, &cntr_fid, NULL, NULL),
			 -ENOTSUP);
	assert_null(cntr_fid);
	free(cntr);
}

/**
 * @brief Helper to open a hardware counter
 *
 * @param[in]  resource     Test resource
 * @param[in]  enable_ep    If true, construct resource with EP enabled;
 *                          if false, leave EP not enabled.
 * @return opened counter fid
 */
static struct fid_cntr *test_efa_hw_cntr_open(struct efa_resource *resource,
					      bool enable_ep)
{
	struct fi_cntr_attr attr = {0};
	struct efadv_comp_cntr_init_attr cc_attr = {0};
	struct efa_domain *efa_domain;
	struct efa_cntr *efa_cntr;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	efa_env.use_hw_cntr = 1;

	if (enable_ep)
		efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);
	else
		efa_unit_test_resource_construct_ep_not_enabled(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	efa_domain = container_of(resource->domain, struct efa_domain,
				  util_domain.domain_fid);
	efa_unit_test_set_hw_cntr_max_values(efa_domain);
	g_efa_unit_test_mocks.efadv_create_comp_cntr = efa_mock_efadv_create_comp_cntr_return_mock;
	g_efa_unit_test_mocks.ibv_destroy_comp_cntr = efa_mock_ibv_destroy_comp_cntr_return_mock;

	assert_int_equal(ofi_memalign((void **) &efa_cntr, EFA_MEM_ALIGNMENT,
				      sizeof(*efa_cntr)), 0);
	memset(efa_cntr, 0, sizeof(*efa_cntr));

	attr.events = FI_CNTR_EVENTS_COMP;
	ret = efa_hw_cntr_open(resource->domain, &attr, efa_cntr, &cntr_fid, NULL, &cc_attr);
	assert_int_equal(ret, FI_SUCCESS);
	assert_non_null(cntr_fid);
	assert_non_null(efa_cntr->ibv_comp_cntr);

	return cntr_fid;
}

/**
 * @brief Test efa_hw_cntr_add calls ibv_inc_comp_cntr and returns success
 */
void test_efa_hw_cntr_add(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid;

	cntr_fid = test_efa_hw_cntr_open(resource, true);
	g_efa_unit_test_mocks.ibv_inc_comp_cntr = efa_mock_ibv_inc_comp_cntr_return_mock;

	assert_int_equal(fi_cntr_add(cntr_fid, 1), FI_SUCCESS);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_adderr calls ibv_inc_err_comp_cntr and returns success
 */
void test_efa_hw_cntr_adderr(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid;

	cntr_fid = test_efa_hw_cntr_open(resource, true);
	g_efa_unit_test_mocks.ibv_inc_err_comp_cntr = efa_mock_ibv_inc_err_comp_cntr_return_mock;

	assert_int_equal(fi_cntr_adderr(cntr_fid, 1), FI_SUCCESS);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_set calls ibv_set_comp_cntr and returns success
 */
void test_efa_hw_cntr_set(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid;

	cntr_fid = test_efa_hw_cntr_open(resource, true);
	g_efa_unit_test_mocks.ibv_set_comp_cntr = efa_mock_ibv_set_comp_cntr_return_mock;

	assert_int_equal(fi_cntr_set(cntr_fid, 1), FI_SUCCESS);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_seterr calls ibv_set_err_comp_cntr and returns success
 */
void test_efa_hw_cntr_seterr(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid;

	cntr_fid = test_efa_hw_cntr_open(resource, true);
	g_efa_unit_test_mocks.ibv_set_err_comp_cntr = efa_mock_ibv_set_err_comp_cntr_return_mock;

	assert_int_equal(fi_cntr_seterr(cntr_fid, 1), FI_SUCCESS);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_read calls ibv_read_comp_cntr and returns the value
 */
void test_efa_hw_cntr_read(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid;

	cntr_fid = test_efa_hw_cntr_open(resource, true);
	g_efa_unit_test_mocks.ibv_read_comp_cntr = efa_mock_ibv_read_comp_cntr_return_mock;

	will_return(efa_mock_ibv_read_comp_cntr_return_mock, 100);
	assert_int_equal(fi_cntr_read(cntr_fid), 100);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_readerr calls ibv_read_err_comp_cntr and returns the value
 */
void test_efa_hw_cntr_readerr(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid;

	cntr_fid = test_efa_hw_cntr_open(resource, true);
	g_efa_unit_test_mocks.ibv_read_err_comp_cntr = efa_mock_ibv_read_err_comp_cntr_return_mock;

	will_return(efa_mock_ibv_read_err_comp_cntr_return_mock, 100);
	assert_int_equal(fi_cntr_readerr(cntr_fid), 100);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Helper to open a hardware counter with a specific wait_obj.
 */
static int test_efa_hw_cntr_open_with_wait_obj(struct efa_resource *resource,
					       enum fi_wait_obj wait_obj,
					       struct fid_cntr **cntr_fid)
{
	struct fi_efa_ops_gda *efa_gda_ops;
	struct fi_cntr_attr attr = {0};
	struct fi_efa_comp_cntr_init_attr efa_attr = {0};
	struct efa_domain *efa_domain;
	int ret;

	efa_env.use_hw_cntr = 1;

	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	ret = fi_open_ops(&resource->domain->fid, FI_EFA_GDA_OPS, 0,
			  (void **)&efa_gda_ops, NULL);
	assert_int_equal(ret, 0);

	efa_domain = container_of(resource->domain, struct efa_domain,
				  util_domain.domain_fid);
	efa_unit_test_set_hw_cntr_max_values(efa_domain);
	g_efa_unit_test_mocks.efadv_create_comp_cntr = efa_mock_efadv_create_comp_cntr_return_mock;
	g_efa_unit_test_mocks.ibv_destroy_comp_cntr = efa_mock_ibv_destroy_comp_cntr_return_mock;

	attr.events = FI_CNTR_EVENTS_COMP;
	attr.wait_obj = wait_obj;
	return efa_gda_ops->cntr_open_ext(resource->domain, &attr,
					  cntr_fid, NULL, &efa_attr);
}

/**
 * @brief Test efa_hw_cntr_wait returns success when counter already meets threshold
 */
void test_efa_hw_cntr_wait_success(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	ret = test_efa_hw_cntr_open_with_wait_obj(resource, FI_WAIT_UNSPEC, &cntr_fid);
	assert_int_equal(ret, FI_SUCCESS);

	g_efa_unit_test_mocks.ibv_read_comp_cntr = efa_mock_ibv_read_comp_cntr_return_mock;
	g_efa_unit_test_mocks.ibv_read_err_comp_cntr = efa_mock_ibv_read_err_comp_cntr_return_mock;

	/* efa_hw_cntr_wait reads err counter once, then reads comp counter */
	will_return(efa_mock_ibv_read_err_comp_cntr_return_mock, 0);
	will_return(efa_mock_ibv_read_comp_cntr_return_mock, 10);

	ret = fi_cntr_wait(cntr_fid, 10, 1000);
	assert_int_equal(ret, FI_SUCCESS);

	fi_close(&cntr_fid->fid);
}

void test_efa_hw_cntr_wait_times_out_after_timeout(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	uint64_t start;
	int ret;

	ret = test_efa_hw_cntr_open_with_wait_obj(resource, FI_WAIT_UNSPEC, &cntr_fid);
	assert_int_equal(ret, FI_SUCCESS);

	g_efa_unit_test_mocks.ibv_read_comp_cntr = efa_mock_ibv_read_comp_cntr_return_mock;
	g_efa_unit_test_mocks.ibv_read_err_comp_cntr = efa_mock_ibv_read_err_comp_cntr_return_mock;
	will_return_always(efa_mock_ibv_read_err_comp_cntr_return_mock, 0);
	will_return_always(efa_mock_ibv_read_comp_cntr_return_mock, 0);

	start = ofi_gettime_ms();
	ret = fi_cntr_wait(cntr_fid, 10, 100);
	assert_int_equal(ret, -FI_ETIMEDOUT);
	assert_true(ofi_gettime_ms() - start >= 100);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_wait returns -FI_EINVAL when wait_obj is FI_WAIT_NONE
 */
void test_efa_hw_cntr_wait_returns_einval_with_wait_none(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	ret = test_efa_hw_cntr_open_with_wait_obj(resource, FI_WAIT_NONE, &cntr_fid);
	assert_int_equal(ret, FI_SUCCESS);

	ret = fi_cntr_wait(cntr_fid, 10, 1000);
	assert_int_equal(ret, -FI_EINVAL);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test cntr_open_ext returns -FI_EOPNOTSUPP when wait_obj is FI_WAIT_FD
 * GPU cannot do a blocking wait because system FDs are only accessible to CPU.
 */
void test_efa_hw_cntr_open_returns_eopnotsupp_with_wait_fd(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	ret = test_efa_hw_cntr_open_with_wait_obj(resource, FI_WAIT_FD, &cntr_fid);
	assert_int_equal(ret, -FI_EOPNOTSUPP);
}

/**
 * @brief Test cntr_open_ext returns -FI_EOPNOTSUPP when wait_obj is FI_WAIT_YIELD
 */
void test_efa_hw_cntr_open_returns_eopnotsupp_with_wait_yield(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	ret = test_efa_hw_cntr_open_with_wait_obj(resource, FI_WAIT_YIELD, &cntr_fid);
	assert_int_equal(ret, -FI_EOPNOTSUPP);
}

/**
 * @brief Verify fi_enable succeeds when ibv_qp_attach_comp_cntr returns 0
 */
void test_efa_hw_cntr_bind_ep(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	cntr_fid = test_efa_hw_cntr_open(resource, false);
	g_efa_unit_test_mocks.ibv_qp_attach_comp_cntr = efa_mock_ibv_qp_attach_comp_cntr_return_mock;
	/* ibv_qp_attach_comp_cntr is deferred to fi_enable when qp is created */
	ret = fi_ep_bind(resource->ep, &cntr_fid->fid, FI_SEND);
	assert_int_equal(ret, 0);

	ret = fi_enable(resource->ep);
	assert_int_equal(ret, 0);

	struct efa_base_ep *base_ep = container_of(resource->ep, struct efa_base_ep, util_ep.ep_fid);
	assert_true(base_ep->efa_qp_enabled);

	fi_close(&resource->ep->fid);
	resource->ep = NULL;

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Verify fi_enable fails when ibv_qp_attach_comp_cntr returns
 *        -ENOTSUP for a counter bound with FI_REMOTE_READ.
 */
void test_efa_hw_cntr_bind_ep_attach_fail(void **state)
{
	struct efa_resource *resource = *state;
	struct fid_cntr *cntr_fid = NULL;
	int ret;

	cntr_fid = test_efa_hw_cntr_open(resource, false);
	g_efa_unit_test_mocks.ibv_qp_attach_comp_cntr = efa_mock_ibv_qp_attach_comp_cntr_return_enotsup;

	ret = fi_ep_bind(resource->ep, &cntr_fid->fid, FI_REMOTE_READ);
	assert_int_equal(ret, 0);

	ret = fi_enable(resource->ep);
	assert_int_equal(ret, -FI_EOPNOTSUPP);

	fi_close(&resource->ep->fid);
	resource->ep = NULL;

	fi_close(&cntr_fid->fid);
}


/**
 * @brief Test fi_cntr_open uses hw counter on efa-direct domain
 *
 * Verify that calling fi_cntr_open (the standard OFI API) on an efa-direct
 * domain with use_hw_cntr enabled results in a counter backed by ibv_comp_cntr.
 */
void test_efa_cntr_open_uses_hw_cntr(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_cntr_attr cntr_attr = {0};
	struct fid_cntr *cntr_fid = NULL;
	struct efa_cntr *efa_cntr;
	struct efa_domain *efa_domain;

	efa_env.use_hw_cntr = 1;
	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	efa_domain = container_of(resource->domain, struct efa_domain,
				  util_domain.domain_fid);
	efa_unit_test_set_hw_cntr_max_values(efa_domain);
	g_efa_unit_test_mocks.efadv_create_comp_cntr = efa_mock_efadv_create_comp_cntr_return_mock;
	g_efa_unit_test_mocks.ibv_destroy_comp_cntr = efa_mock_ibv_destroy_comp_cntr_return_mock;

	cntr_attr.events = FI_CNTR_EVENTS_COMP;
	assert_int_equal(fi_cntr_open(resource->domain, &cntr_attr, &cntr_fid, NULL), 0);
	assert_non_null(cntr_fid);

	efa_cntr = container_of(cntr_fid, struct efa_cntr, util_cntr.cntr_fid);
	assert_non_null(efa_cntr->ibv_comp_cntr);

	fi_close(&cntr_fid->fid);
}

/**
 * @brief Test efa_hw_cntr_open returns -FI_EOPNOTSUPP when use_hw_cntr is 0
 */
void test_efa_hw_cntr_open_use_hw_cntr_disabled(void **state)
{
	struct efa_resource *resource = *state;
	struct fi_cntr_attr attr = {0};
	struct efadv_comp_cntr_init_attr cc_attr = {0};
	struct efa_cntr *cntr;
	struct fid_cntr *cntr_fid = NULL;

	efa_env.use_hw_cntr = 0;
	efa_unit_test_resource_construct(resource, FI_EP_RDM, EFA_DIRECT_FABRIC_NAME);

	cntr = calloc(1, sizeof(*cntr));
	assert_non_null(cntr);

	assert_int_equal(efa_hw_cntr_open(resource->domain, &attr, cntr, &cntr_fid, NULL, &cc_attr),
			 -FI_EOPNOTSUPP);
	assert_null(cntr_fid);
	free(cntr);
}
#else
void test_efa_hw_cntr_open_unsupported_type_bytes(void **state) { skip(); }
void test_efa_hw_cntr_open_max_cntr_value_exceeded(void **state) { skip(); }
void test_efa_hw_cntr_open_ibv_fail(void **state) { skip(); }
void test_efa_hw_cntr_add(void **state) { skip(); }
void test_efa_hw_cntr_adderr(void **state) { skip(); }
void test_efa_hw_cntr_set(void **state) { skip(); }
void test_efa_hw_cntr_seterr(void **state) { skip(); }
void test_efa_hw_cntr_read(void **state) { skip(); }
void test_efa_hw_cntr_readerr(void **state) { skip(); }
void test_efa_hw_cntr_bind_ep(void **state) { skip(); }
void test_efa_hw_cntr_bind_ep_attach_fail(void **state) { skip(); }
void test_efa_hw_cntr_wait_success(void **state) { skip(); }
void test_efa_hw_cntr_wait_times_out_after_timeout(void **state) { skip(); }
void test_efa_hw_cntr_wait_returns_einval_with_wait_none(void **state) { skip(); }
void test_efa_hw_cntr_open_returns_eopnotsupp_with_wait_fd(void **state) { skip(); }
void test_efa_hw_cntr_open_returns_eopnotsupp_with_wait_yield(void **state) { skip(); }
void test_efa_cntr_open_uses_hw_cntr(void **state) { skip(); }
void test_efa_hw_cntr_open_use_hw_cntr_disabled(void **state) { skip(); }
#endif /* HAVE_EFADV_CREATE_COMP_CNTR */
