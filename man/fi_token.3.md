---
layout: page
title: fi_token(3)
tagline: Libfabric Programmer's Manual
---
{% include JB/setup %}

# NAME

fi_token \- Remote memory tokens

fi_mr_token
: Name a range of a registered memory region as a token

fi_token_match
: Check whether an endpoint can use a token

fi_token_resolve
: Insert a token's owner into an address vector and return its RMA target

# SYNOPSIS

```c
#include <rdma/fi_token.h>

#define FI_TOKEN_MAX 640

int fi_mr_token(const struct fi_info *info, struct fid_ep *ep,
    struct fid_mr *mr, const void *mr_buf, uint64_t offset,
    uint64_t len, uint64_t flags, char *token, size_t *token_len);

int fi_token_match(const struct fi_info *info, const char *token,
    size_t token_len, uint64_t flags);

int fi_token_resolve(const struct fi_info *info, struct fid_av *av,
    const char *token, size_t token_len, uint64_t flags,
    fi_addr_t *fi_addr, struct fi_rma_iov *rma_iov);
```

# ARGUMENTS

*info*
: The fi_info structure the endpoint was opened with: its protocol,
  protocol version, address format and memory registration mode.

*ep*
: The endpoint whose name the token carries.  RMA operations on the token
  target this endpoint.

*mr*
: The memory region the range belongs to.

*mr_buf*
: The start of the buffer the region was registered with.  It is used only
  when the domain uses FI_MR_VIRT_ADDR, and may be NULL otherwise.

*offset*
: The offset of the range's first byte from *mr_buf*.

*len*
: The length of the range, in bytes.

*flags*
: Reserved; must be 0.

*token*
: The token: a printable string, written by fi_mr_token and read by
  fi_token_match and fi_token_resolve.

*token_len*
: For fi_mr_token, on input the size of the *token* buffer and on output the
  size the token needs, its terminating NUL included.  For fi_token_match
  and fi_token_resolve, the length of the token string.  The string need not
  be NUL-terminated; a NUL within *token_len* ends it.

*av*
: The address vector the token's owner is inserted into.

*fi_addr*
: On output, the address of the token's owner in *av*.

*rma_iov*
: On output, the target of the token's range, for the RMA calls.

# DESCRIPTION

A token names a range of a registered memory region as a printable string.
A process that owns the region (the owner) makes a token and hands it to
another process (the writer, which may also read), directly or through
processes that only forward it.  The writer resolves the token into an
fi_addr_t and a struct fi_rma_iov and passes them to fi_write(3),
fi_read(3) or the other RMA calls unchanged.  Neither side exchanges
addresses or keys in any other way, and a forwarder need not use libfabric.

A token carries the owner's endpoint name, the protocol the owner's
endpoint speaks, the region's key, and the range's address as the owner's
provider interprets it.  A writer can use a token only if its endpoint
speaks the same protocol, at the same protocol version, as the owner's.
Two providers that speak the same protocol take each other's tokens.

Tokens are for reliable datagram endpoints (FI_EP_RDM), whose peers are
reached through an address vector.  Endpoints of the other types can
neither make nor use them.

## Token format

```
<base>:<size>:ofi1:<wire>:<address>:<key>[:<auth>]
```

Every field but the tag and the wire is lowercase hexadecimal, without a
prefix.

*base*
: The RMA address of the range's first byte: a virtual address when the
  owner's domain uses FI_MR_VIRT_ADDR, an offset into the region otherwise.
  A writer never needs to know which: byte *i* of the range is at
  *base* + *i*.

*size*
: The length of the range, in bytes.

*ofi1*
: The tag, which names the format and its version.

*wire*
: The protocol of the owner's endpoint, as *name*.*version*: the name of
  its fi_ep_attr protocol value, in lowercase and without the FI_PROTO_
  prefix, and its protocol_version in hexadecimal.  For example, an
  endpoint reporting FI_PROTO_XNET at protocol_version 2 has the wire
  `xnet.2`.

*address*
: The owner's endpoint name, as fi_getname(3) returns it: up to 192 bytes.

*key*
: The region's key, as fi_mr_key(3) returns it.

*auth*
: Reserved for an authorization key.  This version of the interface
  neither writes nor accepts it: a token that carries a well-formed one,
  hexadecimal of 1 to 64 bytes, is one it cannot use, and a token that
  carries any other is not well-formed.

The longest token is shorter than FI_TOKEN_MAX bytes, its terminating NUL
included.

## fi_mr_token

fi_mr_token writes a token for *len* bytes starting *offset* bytes into the
region *mr*, which the owner registered starting at *mr_buf*, and which
peers reach through the endpoint *ep*.  The endpoint must be enabled and
its name must be one that peers can insert into their address vectors: an
endpoint bound to a wildcard address, such as INADDR_ANY, cannot make
tokens.
When the domain uses FI_MR_ENDPOINT, the region must be bound to *ep* and
enabled.

fi_mr_token does not check the range against the region: the caller
ensures that it lies within the region.

## fi_token_match

fi_token_match returns 0 if an endpoint opened with *info* can use the
token: the token is well-formed and its wire is the endpoint's.  When the
endpoint's address format is one of the sockaddr formats (FI_SOCKADDR,
FI_SOCKADDR_IP, FI_SOCKADDR_IN, FI_SOCKADDR_IN6 or FI_SOCKADDR_IB), the
token's address must also be of a family and length that format takes, and
must not be a wildcard address.  Addresses in other formats are not
checked.  A process holding endpoints
of several providers or protocols uses it to choose the endpoint for a
token.

## fi_token_resolve

fi_token_resolve makes the checks fi_token_match makes, inserts the owner's
address into *av*, and returns the owner's fi_addr_t in *fi_addr* and the
range's target in *rma_iov*: its address in rma_iov->addr, its length in
rma_iov->len and the region's key in rma_iov->key.

Each successful call inserts the owner's address, as fi_av_insert(3) does.
The caller removes it with fi_av_remove(3) when it no longer needs it.
The address vector must not be opened with FI_EVENT.

# RETURN VALUE

Returns 0 on success.  On error, a negative value corresponding to fabric
errno is returned.  Fabric errno values are defined in `rdma/fi_errno.h`.

# ERRORS

*-FI_EINVAL*
: An argument is invalid, or the token is not a well-formed ofi1 token.

*-FI_EBADFLAGS*
: *flags* is not 0.

*-FI_ETOOSMALL*
: fi_mr_token: the *token* buffer is too small.  *token_len* is set to the
  size needed and the buffer holds an empty string.

*-FI_EOPNOTSUPP*
: The endpoint is not an FI_EP_RDM endpoint, or its protocol has no wire
  name.  fi_mr_token also: the domain uses FI_MR_RAW or keys longer than 64
  bits, or the endpoint's name is longer than a token carries.
  fi_token_match, fi_token_resolve also: the token carries an
  authorization key.

*-FI_ENOPROTOOPT*
: The token's wire is not the endpoint's.

*-FI_EADDRNOTAVAIL*
: fi_mr_token: the endpoint's name is a wildcard address, or does not fit
  the endpoint's address format.  fi_token_match, fi_token_resolve: the
  token's address does not fit the endpoint's address format or is a
  wildcard address, or the address vector did not take it.

*-FI_ENOKEY*
: The region has no key to give.

fi_mr_token and fi_token_resolve also return the errors of fi_getname(3)
and fi_av_insert(3).

# NOTES

A token grants what the region's key grants, to whoever holds it.  The
*base* and *size* fields describe a range, but do not restrict access to
it: a writer that holds the key can reach the whole region.  To lend part
of a region on its own, register that part as a region of its own.

A token holds no reference to the region or the endpoint.  It is usable
for as long as both are, and the provider still accepts the key.

A protocol without a libfabric protocol value, FI_PROTO_UNSPEC among them,
has no wire name and cannot carry tokens.  The wire names are part of the
token format: one is added with each new protocol value and never changed.

A provider layered over another, such as ofi_rxm or ofi_rxd, reports its
own protocol whatever the provider beneath it, so the wire does not say
which provider the owner's endpoint is layered over.  A writer whose
endpoint uses a different one may match and resolve a token for an owner
it cannot reach; owner and writer must layer over the same provider.

The address is the owner's endpoint name as the owner's operating system
lays it out.  Socket addresses are laid out differently on different
operating systems, so a token made on one may not be usable on another.

# SEE ALSO

[`fi_getinfo`(3)](fi_getinfo.3.html),
[`fi_endpoint`(3)](fi_endpoint.3.html),
[`fi_cm`(3)](fi_cm.3.html),
[`fi_mr`(3)](fi_mr.3.html),
[`fi_av`(3)](fi_av.3.html),
[`fi_rma`(3)](fi_rma.3.html)
