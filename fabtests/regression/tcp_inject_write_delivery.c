/*
 * Copyright (c) 2027 OpenFabrics Interfaces Working Group. All rights reserved.
 *
 * This software is available to you under a choice of one of two
 * licenses.  You may choose to be licensed under the terms of the GNU
 * General Public License (GPL) Version 2, available from the file
 * COPYING in the main directory of this source tree, or the
 * BSD license below:
 *
 *     Redistribution and use in source and binary forms, with or
 *     without modification, are permitted provided that the following
 *     conditions are met:
 *
 *      - Redistributions of source code must retain the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer.
 *
 *      - Redistributions in binary form must reproduce the above
 *        copyright notice, this list of conditions and the following
 *        disclaimer in the documentation and/or other materials
 *        provided with the distribution.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*
 * Regression test for prov/tcp fi_inject_write and fi_inject_writedata
 * honoring endpoint tx_attr->op_flags completion semantics
 * (FI_DELIVERY_COMPLETE, FI_COMMIT_COMPLETE, FI_TRANSMIT_COMPLETE).
 *
 * Both initiator and target explicitly request FI_PROGRESS_MANUAL so the
 * test can pause target RX progress and verify that the initiator write
 * counter does not advance before the target processes the write and
 * sends its software ACK.
 */

#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <rdma/fabric.h>
#include <rdma/fi_cm.h>
#include <rdma/fi_domain.h>
#include <rdma/fi_endpoint.h>
#include <rdma/fi_eq.h>
#include <rdma/fi_errno.h>
#include <rdma/fi_rma.h>

#define PROGRESS_POLLS_BEFORE_RX 50
#define PROGRESS_POLLS_AFTER_RX 2000
#define POLL_SLEEP_US 1000
#define WARMUP_VAL 0x1111222233334444ULL
#define PAYLOAD_VAL 0x5566778899AABBCCULL
#define TEST_CQ_DATA 0xCAFEBABE12345678ULL

#define CHECK_FI(expr) do {						\
	ssize_t _r = (expr);						\
	if (_r < 0) {							\
		fprintf(stderr, "%s:%d: %s failed: %zd (%s)\n",		\
			__FILE__, __LINE__, #expr, _r,			\
			fi_strerror((int) -_r));			\
		ret = (int) _r;						\
		goto out;						\
	}								\
} while (0)

static int poll_tx_cq_empty(struct fid_cq *cq)
{
	struct fi_cq_data_entry entry;
	ssize_t ret;

	ret = fi_cq_read(cq, &entry, 1);
	if (ret == -FI_EAGAIN || ret == 0)
		return 0;

	fprintf(stderr, "unexpected TX CQ event/error: ret=%zd flags=0x%"
		PRIx64 "\n", ret, ret > 0 ? (uint64_t) entry.flags : UINT64_C(0));
	return -FI_EIO;
}

static int verify_inject_phase(struct fid_ep *cep, struct fid_cq *ccq,
			       struct fid_cntr *wr_cntr, struct fid_cq *scq,
			       fi_addr_t peer, uint64_t raddr, uint64_t rkey,
			       volatile uint64_t *target_buf,
			       uint64_t tx_op_flags, int use_data,
			       uint64_t base_cntr)
{
	uint64_t val = PAYLOAD_VAL;
	uint64_t cnt_before, cnt_after, cnt_err;
	struct fi_cq_data_entry entry;
	int rem_cq_count = 0;
	int expect_ack;
	int submitted = 0;
	ssize_t rc = -FI_EAGAIN;
	int i;

	/*
	 * In prov/tcp, xnet_set_commit_flags() requests a peer ACK for
	 * FI_TRANSMIT_COMPLETE, FI_DELIVERY_COMPLETE, and FI_COMMIT_COMPLETE.
	 */
	expect_ack = !!(tx_op_flags & (FI_DELIVERY_COMPLETE |
				       FI_COMMIT_COMPLETE |
				       FI_TRANSMIT_COMPLETE));

	for (i = 0; i < PROGRESS_POLLS_AFTER_RX; i++) {
		if (use_data)
			rc = fi_inject_writedata(cep, &val, sizeof(val),
						 TEST_CQ_DATA, peer,
						 raddr, rkey);
		else
			rc = fi_inject_write(cep, &val, sizeof(val),
					     peer, raddr, rkey);
		if (rc == 0) {
			submitted = 1;
			break;
		}
		if (rc != -FI_EAGAIN) {
			fprintf(stderr, "fi_inject_write%s failed: %zd (%s)\n",
				use_data ? "data" : "", rc,
				fi_strerror((int) -rc));
			return (int) rc;
		}
		if (poll_tx_cq_empty(ccq))
			return -FI_EIO;
		usleep(POLL_SLEEP_US);
	}
	if (!submitted) {
		fprintf(stderr, "fi_inject_write%s timed out with EAGAIN\n",
			use_data ? "data" : "");
		return -FI_ETIMEDOUT;
	}

	/*
	 * Progress only the initiator while the target does not progress RX.
	 * With ACK-backed completion flags, the write counter must remain at
	 * base_cntr until the target receives the write and sends an ACK.
	 * Without them, local completion advances the counter without target
	 * RX progress.
	 */
	if (expect_ack) {
		for (i = 0; i < PROGRESS_POLLS_BEFORE_RX; i++) {
			if (poll_tx_cq_empty(ccq))
				return -FI_EIO;
			(void) fi_cntr_read(wr_cntr);
			usleep(POLL_SLEEP_US);
		}
		cnt_before = fi_cntr_read(wr_cntr);
		if (cnt_before != base_cntr) {
			fprintf(stderr,
				"FAIL: counter advanced before target RX "
				"(op_flags=0x%" PRIx64 ", use_data=%d, cnt=%"
				PRIu64 ", expected=%" PRIu64 ", target=0x%"
				PRIx64 ")\n",
				tx_op_flags, use_data, cnt_before, base_cntr,
				(uint64_t) *target_buf);
			return -FI_EIO;
		}
	} else {
		for (i = 0; i < PROGRESS_POLLS_AFTER_RX; i++) {
			if (poll_tx_cq_empty(ccq))
				return -FI_EIO;
			if (fi_cntr_read(wr_cntr) >= base_cntr + 1)
				break;
			usleep(POLL_SLEEP_US);
		}
		cnt_before = fi_cntr_read(wr_cntr);
		if (cnt_before != base_cntr + 1) {
			fprintf(stderr,
				"FAIL: default inject did not complete locally "
				"(op_flags=0x%" PRIx64 ", cnt=%" PRIu64
				", expected=%" PRIu64 ")\n",
				tx_op_flags, cnt_before, base_cntr + 1);
			return -FI_EIO;
		}
	}

	/* Now progress both target and initiator until completion. */
	for (i = 0; i < PROGRESS_POLLS_AFTER_RX; i++) {
		ssize_t sr = fi_cq_read(scq, &entry, 1);
		if (sr == 1) {
			if (!use_data) {
				fprintf(stderr,
					"unexpected target CQ event for "
					"fi_inject_write: flags=0x%" PRIx64 "\n",
					(uint64_t) entry.flags);
				return -FI_EIO;
			}
			if ((entry.flags &
			     (FI_REMOTE_WRITE | FI_REMOTE_CQ_DATA)) !=
			    (FI_REMOTE_WRITE | FI_REMOTE_CQ_DATA) ||
			    entry.data != TEST_CQ_DATA) {
				fprintf(stderr,
					"unexpected target CQ data/flags: "
					"flags=0x%" PRIx64 " data=0x%" PRIx64
					"\n",
					(uint64_t) entry.flags,
					(uint64_t) entry.data);
				return -FI_EIO;
			}
			rem_cq_count++;
		} else if (sr < 0 && sr != -FI_EAGAIN) {
			fprintf(stderr, "target fi_cq_read error: %zd (%s)\n",
				sr, fi_strerror((int) -sr));
			return (int) sr;
		}

		if (poll_tx_cq_empty(ccq))
			return -FI_EIO;

		if (fi_cntr_read(wr_cntr) >= base_cntr + 1 &&
		    *target_buf == val && (!use_data || rem_cq_count > 0))
			break;
		usleep(POLL_SLEEP_US);
	}

	/* Drain once more to catch any duplicate target or spurious TX CQ. */
	if (poll_tx_cq_empty(ccq))
		return -FI_EIO;
	if (fi_cq_read(scq, &entry, 1) > 0) {
		fprintf(stderr, "unexpected extra target CQ event\n");
		return -FI_EIO;
	}

	cnt_after = fi_cntr_read(wr_cntr);
	cnt_err = fi_cntr_readerr(wr_cntr);
	if (cnt_after != base_cntr + 1 || cnt_err != 0 || *target_buf != val ||
	    (use_data && rem_cq_count != 1) || (!use_data && rem_cq_count != 0)) {
		fprintf(stderr,
			"FAIL: post-RX check failed (op_flags=0x%" PRIx64
			", use_data=%d, cnt=%" PRIu64 ", err=%" PRIu64
			", target=0x%" PRIx64 ", rem_cq=%d)\n",
			tx_op_flags, use_data, cnt_after, cnt_err,
			(uint64_t) *target_buf, rem_cq_count);
		return -FI_EIO;
	}

	return 0;
}

static int run_rdm_case(const char *provider, const char *node,
			uint64_t tx_op_flags, int use_data)
{
	struct fi_info *hints = NULL, *sinfo = NULL, *cinfo = NULL;
	struct fid_fabric *sfab = NULL, *cfab = NULL;
	struct fid_domain *sdom = NULL, *cdom = NULL;
	struct fid_ep *sep = NULL, *cep = NULL;
	struct fid_cq *scq = NULL, *ccq = NULL;
	struct fid_cntr *wr_cntr = NULL;
	struct fid_av *sav = NULL, *cav = NULL;
	struct fid_mr *smr = NULL;
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_DATA, .size = 64 };
	struct fi_av_attr av_attr = { .type = FI_AV_TABLE, .count = 4 };
	struct fi_cntr_attr cntr_attr = { .events = FI_CNTR_EVENTS_COMP };
	char saddr[128], caddr[128];
	size_t slen = sizeof(saddr), clen = sizeof(caddr);
	fi_addr_t s_fiaddr = FI_ADDR_UNSPEC, c_fiaddr = FI_ADDR_UNSPEC;
	volatile uint64_t target_buf = 0;
	uint64_t warm = WARMUP_VAL;
	uint64_t rkey, raddr;
	int warmup_sent = 0;
	int ret = 0, i;

	hints = fi_allocinfo();
	if (!hints)
		return -FI_ENOMEM;

	hints->ep_attr->type = FI_EP_RDM;
	hints->caps = FI_RMA | FI_WRITE | FI_REMOTE_WRITE;
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_VIRT_ADDR |
				      FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->domain_attr->data_progress = FI_PROGRESS_MANUAL;
	hints->domain_attr->control_progress = FI_PROGRESS_MANUAL;
	hints->fabric_attr->prov_name = strdup(provider);
	if (!hints->fabric_attr->prov_name) {
		ret = -FI_ENOMEM;
		goto out;
	}

	CHECK_FI(fi_getinfo(FI_VERSION(1, 20), node, "0", FI_SOURCE,
			    hints, &sinfo));
	hints->tx_attr->op_flags = tx_op_flags;
	CHECK_FI(fi_getinfo(FI_VERSION(1, 20), node, "0", FI_SOURCE,
			    hints, &cinfo));
	if (sinfo->domain_attr->data_progress != FI_PROGRESS_MANUAL ||
	    cinfo->domain_attr->data_progress != FI_PROGRESS_MANUAL) {
		fprintf(stderr, "provider %s did not honor FI_PROGRESS_MANUAL\n",
			provider);
		ret = -FI_ENOSYS;
		goto out;
	}
	cinfo->tx_attr->op_flags |= tx_op_flags;

	CHECK_FI(fi_fabric(sinfo->fabric_attr, &sfab, NULL));
	CHECK_FI(fi_domain(sfab, sinfo, &sdom, NULL));
	CHECK_FI(fi_cq_open(sdom, &cq_attr, &scq, NULL));
	CHECK_FI(fi_av_open(sdom, &av_attr, &sav, NULL));
	CHECK_FI(fi_endpoint(sdom, sinfo, &sep, NULL));
	CHECK_FI(fi_ep_bind(sep, &scq->fid, FI_TRANSMIT | FI_RECV));
	CHECK_FI(fi_ep_bind(sep, &sav->fid, 0));
	CHECK_FI(fi_enable(sep));

	CHECK_FI(fi_fabric(cinfo->fabric_attr, &cfab, NULL));
	CHECK_FI(fi_domain(cfab, cinfo, &cdom, NULL));
	CHECK_FI(fi_cq_open(cdom, &cq_attr, &ccq, NULL));
	CHECK_FI(fi_cntr_open(cdom, &cntr_attr, &wr_cntr, NULL));
	CHECK_FI(fi_av_open(cdom, &av_attr, &cav, NULL));
	CHECK_FI(fi_endpoint(cdom, cinfo, &cep, NULL));
	CHECK_FI(fi_ep_bind(cep, &ccq->fid, FI_TRANSMIT | FI_RECV));
	CHECK_FI(fi_ep_bind(cep, &wr_cntr->fid, FI_WRITE));
	CHECK_FI(fi_ep_bind(cep, &cav->fid, 0));
	CHECK_FI(fi_enable(cep));

	CHECK_FI(fi_getname(&sep->fid, saddr, &slen));
	CHECK_FI(fi_getname(&cep->fid, caddr, &clen));
	if (fi_av_insert(cav, saddr, 1, &s_fiaddr, 0, NULL) != 1 ||
	    fi_av_insert(sav, caddr, 1, &c_fiaddr, 0, NULL) != 1) {
		ret = -FI_EIO;
		goto out;
	}

	CHECK_FI(fi_mr_reg(sdom, (void *) &target_buf, sizeof(target_buf),
			   FI_REMOTE_WRITE, 0, 0, 0, &smr, NULL));
	rkey = fi_mr_key(smr);
	raddr = (sinfo->domain_attr->mr_mode & FI_MR_VIRT_ADDR) ?
		(uint64_t) (uintptr_t) &target_buf : 0;

	/* Establish the RDM connection with a warm-up write. */
	for (i = 0; i < PROGRESS_POLLS_AFTER_RX; i++) {
		ssize_t r = fi_inject_write(cep, &warm, sizeof(warm),
					    s_fiaddr, raddr, rkey);
		if (r == 0) {
			warmup_sent = 1;
			break;
		}
		if (r != -FI_EAGAIN) {
			ret = (int) r;
			goto out;
		}
		CHECK_FI(poll_tx_cq_empty(scq));
		CHECK_FI(poll_tx_cq_empty(ccq));
		usleep(POLL_SLEEP_US);
	}
	if (!warmup_sent) {
		fprintf(stderr, "RDM warmup submit timed out with EAGAIN\n");
		ret = -FI_ETIMEDOUT;
		goto out;
	}
	for (i = 0; i < PROGRESS_POLLS_AFTER_RX &&
		    (target_buf != warm || fi_cntr_read(wr_cntr) < 1); i++) {
		CHECK_FI(poll_tx_cq_empty(scq));
		CHECK_FI(poll_tx_cq_empty(ccq));
		usleep(POLL_SLEEP_US);
	}
	if (target_buf != warm || fi_cntr_read(wr_cntr) != 1 ||
	    fi_cntr_readerr(wr_cntr) != 0) {
		fprintf(stderr, "RDM warmup failed (cnt=%" PRIu64 ", err=%"
			PRIu64 ")\n", fi_cntr_read(wr_cntr),
			fi_cntr_readerr(wr_cntr));
		ret = -FI_ETIMEDOUT;
		goto out;
	}

	ret = verify_inject_phase(cep, ccq, wr_cntr, scq, s_fiaddr,
				  raddr, rkey, &target_buf,
				  tx_op_flags, use_data, 1);

out:
	if (cep)
		(void) fi_close(&cep->fid);
	if (sep)
		(void) fi_close(&sep->fid);
	if (smr)
		(void) fi_close(&smr->fid);
	if (cav)
		(void) fi_close(&cav->fid);
	if (wr_cntr)
		(void) fi_close(&wr_cntr->fid);
	if (ccq)
		(void) fi_close(&ccq->fid);
	if (cdom)
		(void) fi_close(&cdom->fid);
	if (cfab)
		(void) fi_close(&cfab->fid);
	if (sav)
		(void) fi_close(&sav->fid);
	if (scq)
		(void) fi_close(&scq->fid);
	if (sdom)
		(void) fi_close(&sdom->fid);
	if (sfab)
		(void) fi_close(&sfab->fid);
	if (sinfo)
		fi_freeinfo(sinfo);
	if (cinfo)
		fi_freeinfo(cinfo);
	if (hints)
		fi_freeinfo(hints);
	return ret;
}

static int run_msg_case(const char *provider, const char *node,
			uint64_t tx_op_flags, int use_data)
{
	struct fi_info *hints = NULL, *pinfo = NULL, *cinfo = NULL;
	struct fi_info *req_info = NULL;
	struct fid_fabric *sfab = NULL, *cfab = NULL;
	struct fid_domain *sdom = NULL, *cdom = NULL;
	struct fid_pep *pep = NULL;
	struct fid_ep *sep = NULL, *cep = NULL;
	struct fid_eq *seq = NULL, *ceq = NULL;
	struct fid_cq *scq = NULL, *ccq = NULL;
	struct fid_cntr *wr_cntr = NULL;
	struct fid_mr *smr = NULL;
	struct fi_eq_attr eq_attr = { .wait_obj = FI_WAIT_NONE };
	struct fi_cq_attr cq_attr = { .format = FI_CQ_FORMAT_DATA, .size = 64 };
	struct fi_cntr_attr cntr_attr = { .events = FI_CNTR_EVENTS_COMP };
	struct fi_eq_cm_entry cm_entry;
	uint32_t event;
	char saddr[128];
	size_t slen = sizeof(saddr);
	volatile uint64_t target_buf = 0;
	uint64_t rkey, raddr;
	int req_mr_mode = 0;
	int s_conn = 0, c_conn = 0;
	int ret = 0, i;

	hints = fi_allocinfo();
	if (!hints)
		return -FI_ENOMEM;

	hints->ep_attr->type = FI_EP_MSG;
	hints->caps = FI_RMA | FI_WRITE | FI_REMOTE_WRITE;
	hints->domain_attr->mr_mode = FI_MR_LOCAL | FI_MR_VIRT_ADDR |
				      FI_MR_ALLOCATED | FI_MR_PROV_KEY;
	hints->domain_attr->data_progress = FI_PROGRESS_MANUAL;
	hints->domain_attr->control_progress = FI_PROGRESS_MANUAL;
	hints->fabric_attr->prov_name = strdup(provider);
	if (!hints->fabric_attr->prov_name) {
		ret = -FI_ENOMEM;
		goto out;
	}

	CHECK_FI(fi_getinfo(FI_VERSION(1, 20), node, "0", FI_SOURCE,
			    hints, &pinfo));
	CHECK_FI(fi_fabric(pinfo->fabric_attr, &sfab, NULL));
	CHECK_FI(fi_eq_open(sfab, &eq_attr, &seq, NULL));
	CHECK_FI(fi_passive_ep(sfab, pinfo, &pep, NULL));
	CHECK_FI(fi_pep_bind(pep, &seq->fid, 0));
	CHECK_FI(fi_listen(pep));
	CHECK_FI(fi_getname(&pep->fid, saddr, &slen));

	hints->dest_addr = malloc(slen);
	if (!hints->dest_addr) {
		ret = -FI_ENOMEM;
		goto out;
	}
	memcpy(hints->dest_addr, saddr, slen);
	hints->dest_addrlen = slen;
	hints->tx_attr->op_flags = tx_op_flags;
	CHECK_FI(fi_getinfo(FI_VERSION(1, 20), NULL, NULL, 0, hints, &cinfo));
	if (cinfo->domain_attr->data_progress != FI_PROGRESS_MANUAL) {
		fprintf(stderr, "provider %s did not honor FI_PROGRESS_MANUAL\n",
			provider);
		ret = -FI_ENOSYS;
		goto out;
	}
	cinfo->tx_attr->op_flags |= tx_op_flags;

	CHECK_FI(fi_fabric(cinfo->fabric_attr, &cfab, NULL));
	CHECK_FI(fi_eq_open(cfab, &eq_attr, &ceq, NULL));
	CHECK_FI(fi_domain(cfab, cinfo, &cdom, NULL));
	CHECK_FI(fi_cq_open(cdom, &cq_attr, &ccq, NULL));
	CHECK_FI(fi_cntr_open(cdom, &cntr_attr, &wr_cntr, NULL));
	CHECK_FI(fi_endpoint(cdom, cinfo, &cep, NULL));
	CHECK_FI(fi_ep_bind(cep, &ceq->fid, 0));
	CHECK_FI(fi_ep_bind(cep, &ccq->fid, FI_TRANSMIT | FI_RECV));
	CHECK_FI(fi_ep_bind(cep, &wr_cntr->fid, FI_WRITE));
	CHECK_FI(fi_enable(cep));
	CHECK_FI(fi_connect(cep, cinfo->dest_addr, NULL, 0));

	/* Accept on passive EP and finish handshake. */
	for (i = 0; i < PROGRESS_POLLS_AFTER_RX && (!s_conn || !c_conn); i++) {
		ssize_t er = fi_eq_read(seq, &event, &cm_entry,
					sizeof(cm_entry), 0);
		if (er > 0) {
			if (event == FI_CONNREQ) {
				req_info = cm_entry.info;
				if (req_info->domain_attr->data_progress !=
				    FI_PROGRESS_MANUAL) {
					ret = -FI_ENOSYS;
					goto out;
				}
				req_mr_mode = req_info->domain_attr->mr_mode;
				CHECK_FI(fi_domain(sfab, req_info,
						   &sdom, NULL));
				CHECK_FI(fi_cq_open(sdom, &cq_attr,
						    &scq, NULL));
				CHECK_FI(fi_endpoint(sdom, req_info,
						     &sep, NULL));
				fi_freeinfo(req_info);
				req_info = NULL;
				CHECK_FI(fi_ep_bind(sep, &seq->fid, 0));
				CHECK_FI(fi_ep_bind(sep, &scq->fid,
						    FI_TRANSMIT | FI_RECV));
				CHECK_FI(fi_enable(sep));
				CHECK_FI(fi_accept(sep, NULL, 0));
			} else if (event == FI_CONNECTED) {
				s_conn = 1;
			}
		} else if (er != -FI_EAGAIN) {
			ret = (int) er;
			goto out;
		}

		er = fi_eq_read(ceq, &event, &cm_entry, sizeof(cm_entry), 0);
		if (er > 0 && event == FI_CONNECTED) {
			c_conn = 1;
		} else if (er < 0 && er != -FI_EAGAIN) {
			ret = (int) er;
			goto out;
		}
		usleep(POLL_SLEEP_US);
	}
	if (!s_conn || !c_conn) {
		fprintf(stderr, "MSG connect handshake timed out\n");
		ret = -FI_ETIMEDOUT;
		goto out;
	}

	CHECK_FI(fi_mr_reg(sdom, (void *) &target_buf, sizeof(target_buf),
			   FI_REMOTE_WRITE, 0, 0, 0, &smr, NULL));
	rkey = fi_mr_key(smr);
	raddr = (req_mr_mode & FI_MR_VIRT_ADDR) ?
		(uint64_t) (uintptr_t) &target_buf : 0;

	ret = verify_inject_phase(cep, ccq, wr_cntr, scq, 0,
				  raddr, rkey, &target_buf,
				  tx_op_flags, use_data, 0);

out:
	if (req_info) {
		if (pep && !sep)
			(void) fi_reject(pep, req_info->handle, NULL, 0);
		fi_freeinfo(req_info);
	}
	if (cep)
		(void) fi_close(&cep->fid);
	if (sep)
		(void) fi_close(&sep->fid);
	if (smr)
		(void) fi_close(&smr->fid);
	if (wr_cntr)
		(void) fi_close(&wr_cntr->fid);
	if (ccq)
		(void) fi_close(&ccq->fid);
	if (cdom)
		(void) fi_close(&cdom->fid);
	if (ceq)
		(void) fi_close(&ceq->fid);
	if (cfab)
		(void) fi_close(&cfab->fid);
	if (scq)
		(void) fi_close(&scq->fid);
	if (sdom)
		(void) fi_close(&sdom->fid);
	if (pep)
		(void) fi_close(&pep->fid);
	if (seq)
		(void) fi_close(&seq->fid);
	if (sfab)
		(void) fi_close(&sfab->fid);
	if (pinfo)
		fi_freeinfo(pinfo);
	if (cinfo)
		fi_freeinfo(cinfo);
	if (hints)
		fi_freeinfo(hints);
	return ret;
}

static void usage(const char *prog)
{
	fprintf(stderr, "Usage: %s [-p provider] [-s node]\n", prog);
}

int main(int argc, char **argv)
{
	const char *provider = "tcp";
	const char *node = "127.0.0.1";
	struct {
		const char *name;
		int is_msg;
		uint64_t op_flags;
		int use_data;
	} cases[] = {
		{ "rdm inject_write FI_DELIVERY_COMPLETE",
		  0, FI_DELIVERY_COMPLETE, 0 },
		{ "rdm inject_writedata FI_DELIVERY_COMPLETE",
		  0, FI_DELIVERY_COMPLETE, 1 },
		{ "rdm inject_write FI_COMMIT_COMPLETE",
		  0, FI_COMMIT_COMPLETE, 0 },
		{ "rdm inject_write FI_TRANSMIT_COMPLETE",
		  0, FI_TRANSMIT_COMPLETE, 0 },
		{ "rdm inject_write default",
		  0, 0, 0 },
		{ "msg inject_write FI_DELIVERY_COMPLETE",
		  1, FI_DELIVERY_COMPLETE, 0 },
		{ "msg inject_writedata FI_DELIVERY_COMPLETE",
		  1, FI_DELIVERY_COMPLETE, 1 },
		{ "msg inject_write FI_COMMIT_COMPLETE",
		  1, FI_COMMIT_COMPLETE, 0 },
		{ "msg inject_write default",
		  1, 0, 0 },
	};
	size_t i;
	int op, ret = 0;

	while ((op = getopt(argc, argv, "p:s:h")) != -1) {
		switch (op) {
		case 'p':
			provider = optarg;
			break;
		case 's':
			node = optarg;
			break;
		case 'h':
			usage(argv[0]);
			return EXIT_SUCCESS;
		default:
			usage(argv[0]);
			return EXIT_FAILURE;
		}
	}

	for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
		int r = cases[i].is_msg
			? run_msg_case(provider, node, cases[i].op_flags,
				       cases[i].use_data)
			: run_rdm_case(provider, node, cases[i].op_flags,
				       cases[i].use_data);
		printf("%s: %s\n", cases[i].name, r ? "FAIL" : "PASS");
		if (r)
			ret = 1;
	}

	return ret ? EXIT_FAILURE : EXIT_SUCCESS;
}
