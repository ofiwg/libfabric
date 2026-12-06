---
layout: page
title: fi_ucx(7)
tagline: Libfabric Programmer's Manual
---
{% include JB/setup %}

# NAME

fi_ucx \- The UCX Fabric Provider

# OVERVIEW

The *ucx* provider runs over the UCX library
that is currently supported by the NVIDIA Infiniband fabrics.
The *ucx* provider makes use of UCX tag matching API in order to
implement a limited set of the libfabric data transfer APIs.

Supported UCP API version: 1.0

# LIMITATIONS

The *ucx* provider doesn't support all the features defined in the
libfabric API. Here are some of the limitations:

Endpoint types
: The only supported type is *FI_EP_RDM*.

Endpoint capabilities
: Endpoints support data transfer capabilities *FI_MSG*, *FI_TAGGED*,
  *FI_RMA* and *FI_MULTI_RECV*.

Threading
: The supported threading mode is *FI_THREAD_DOMAIN*, i.e. the *ucx*
  provider is not thread safe.

# RUNTIME PARAMETERS

*FI_UCX_CONFIG*
: The path to the UCX configuration file (default: none).

*FI_UCX_TINJECT_LIMIT*
: Maximal tinject message size (default: 1024).

*FI_UCX_NS_ENABLE*
: Enforce usage of name server functionality for UCX provider
  (default: disabled).

*FI_UCX_NS_PORT*
: UCX provider's name server port (default: 12345).

*FI_UCX_NS_IFACE*
: IPv4 network interface for UCX provider's name server
  (default: any).

*FI_UCX_CHECK_REQ_LEAK*
: Check request leak (default: disabled).

*FI_UCX_SINGLE_THREAD*
: Only use a single thread for all UCX operations (default: disabled).

*FI_UCX_INJECT_FAST_CMPL*
: Issue inject sends with UCP fast completion (default: enabled). Inject
  operations wait for the UCX send to complete locally; with fast
  completion UCX does not use the rendezvous protocol for them (unless
  an explicit UCX_RNDV_THRESH below the inject size is configured, in
  which case the inject size is lowered), so they never wait for the
  receiver to post a matching receive. Disabling this restores the
  previous behavior, where an inject send that UCX sends by rendezvous
  (UCX lowers its rendezvous threshold as UCX_NUM_PPN grows) blocks
  until the peer receives it and can deadlock peers that inject to
  each other before receiving. Applications can detect that the
  provider implements non-blocking inject by checking for this
  parameter with fi_getparams().

# SEE ALSO

[`fabric`(7)](fabric.7.html),
[`fi_provider`(7)](fi_provider.7.html),
