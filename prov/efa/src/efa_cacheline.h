/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0-only */
/* SPDX-FileCopyrightText: Copyright Amazon.com, Inc. or its affiliates. All rights reserved. */

#ifndef _EFA_CACHELINE_H
#define _EFA_CACHELINE_H

#include <assert.h>
#include <stddef.h>

/*
 * Compile time checks of where a struct's members sit in cache lines. A
 * struct laid out for its cache footprint states the layout with these, so a
 * change that moves a member to another line, or grows the fast path by a
 * cache line, fails to build.
 *
 * The checks are only compiled when ENABLE_EFA_CHECK_STRUCT_ORDERING is
 * defined (configure --enable-efa-check-struct-ordering). Without it every
 * macro below expands to nothing, so a struct has the same layout and the
 * same source either way.
 *
 * Fields that share a purpose are put in a group. A group starts with
 * EFA_CACHELINE_GROUP_BEGIN(name) and ends with EFA_CACHELINE_GROUP_END(name).
 * The two markers are zero sized members, so they take no space. After the
 * struct, the EFA_ASSERT_GROUP_* macros check where the group sits.
 *
 * A marker only needs 1-byte alignment, so the begin marker sits where the
 * previous member ends, before any padding the group's first member needs.
 * The checks of where a group starts therefore take the group's first
 * member, and also check that it is the first member.
 *
 *	struct my_struct {
 *		EFA_CACHELINE_GROUP_BEGIN(tx)
 *		int hot;
 *		EFA_CACHELINE_GROUP_END(tx)
 *		int cold;
 *	};
 *	EFA_ASSERT_GROUP_MEMBER(struct my_struct, tx, hot);
 *	EFA_ASSERT_GROUP_IN_CACHELINE(struct my_struct, tx, hot);
 *	EFA_ASSERT_FAST_PATH_MAX_CACHELINES(struct my_struct, tx, 1);
 *
 * The fields after the last group are the slow path. They need no group.
 * Adding an int to the tx group passes. Adding a uint64_t[100] fails,
 * because the fast path no longer fits in one cache line.
 */

#define EFA_CACHELINE_SIZE	(64)

#define EFA_CACHELINE_OF(off)	((off) / EFA_CACHELINE_SIZE)
#define EFA_FIELD_END(type, m)	(offsetof(type, m) + sizeof(((type *) 0)->m) - 1)

#ifdef ENABLE_EFA_CHECK_STRUCT_ORDERING

#define EFA_STRUCT_CHECK(cond, msg)	static_assert(cond, msg)

/** Zero sized members that mark where a group starts and ends. */
#define EFA_CACHELINE_GROUP_BEGIN(group)	char efa_cl_begin__##group[0];
#define EFA_CACHELINE_GROUP_END(group)		char efa_cl_end__##group[0];

#else /* ENABLE_EFA_CHECK_STRUCT_ORDERING */

#define EFA_STRUCT_CHECK(cond, msg)	static_assert(1, "struct ordering checks are off")

#define EFA_CACHELINE_GROUP_BEGIN(group)
#define EFA_CACHELINE_GROUP_END(group)

#endif /* ENABLE_EFA_CHECK_STRUCT_ORDERING */

/**
 * Offset of a group's begin marker. Alignment padding for the group's first
 * member can follow it, so it can be lower than the group's first byte.
 */
#define EFA_GROUP_BEGIN_MARKER(type, group)					\
	offsetof(type, efa_cl_begin__##group)

/** Offset of the first byte of a group whose first member is first. */
#define EFA_GROUP_START(type, first)	offsetof(type, first)

/** Offset of the byte after the last byte of a group. */
#define EFA_GROUP_STOP(type, group)	offsetof(type, efa_cl_end__##group)

/** off rounded up to a multiple of align. */
#define EFA_ALIGN_UP(off, align)						\
	(((off) + (align) - 1) / (align) * (align))

/** Member m of type lies entirely in cache line cl. */
#define EFA_ASSERT_FIELD_IN_CACHELINE(type, m, cl)				\
	EFA_STRUCT_CHECK(EFA_CACHELINE_OF(offsetof(type, m)) == (cl) &&		\
			 EFA_CACHELINE_OF(EFA_FIELD_END(type, m)) == (cl),	\
			 #type "." #m " must be in cache line " #cl)

/** Member m starts a cache line. */
#define EFA_ASSERT_FIELD_STARTS_CACHELINE(type, m)				\
	EFA_STRUCT_CHECK(offsetof(type, m) % EFA_CACHELINE_SIZE == 0,		\
			 #type "." #m " must start a cache line")

/** Member m spans at most n cache lines. */
#define EFA_ASSERT_FIELD_MAX_CACHELINES(type, m, n)				\
	EFA_STRUCT_CHECK(EFA_CACHELINE_OF(EFA_FIELD_END(type, m)) -		\
			 EFA_CACHELINE_OF(offsetof(type, m)) < (n),		\
			 #type "." #m " must fit in " #n " cache lines")

/** Type fits in n cache lines. */
#define EFA_ASSERT_MAX_CACHELINES(type, n)					\
	EFA_STRUCT_CHECK(sizeof(type) <= (n) * EFA_CACHELINE_SIZE,		\
			 #type " must fit in " #n " cache lines")

/**
 * Struct t is defined in shared code and a struct of ours embeds it. Put this
 * after our struct. A change to t that changes its size moves the fields that
 * follow it, so the build fails and the layout of our struct is reviewed.
 * Do not use this on a lock, its size differs by architecture.
 */
#define EFA_ASSERT_SHARED_STRUCT_SIZE(t, size)					\
	EFA_STRUCT_CHECK(sizeof(t) == (size),					\
			 #t " is defined in shared code, its size changed")

/** Member m of type lies inside the group. */
#define EFA_ASSERT_GROUP_MEMBER(type, group, m)					\
	EFA_STRUCT_CHECK(offsetof(type, m) >=					\
			 EFA_GROUP_BEGIN_MARKER(type, group) &&			\
			 offsetof(type, m) + sizeof(((type *) 0)->m) <=		\
			 EFA_GROUP_STOP(type, group),				\
			 #type "." #m " must stay in the " #group " group")

/**
 * Member first is the group's first member: it starts at the begin marker,
 * or after the padding its alignment needs.
 */
#define EFA_ASSERT_GROUP_FIRST_MEMBER(type, group, first)			\
	EFA_STRUCT_CHECK(offsetof(type, first) ==				\
			 EFA_ALIGN_UP(EFA_GROUP_BEGIN_MARKER(type, group),	\
				      __alignof__(((type *) 0)->first)),	\
			 #type "." #first " must be the first member of the "	\
			 #group " group")

/** The whole group, whose first member is first, lies in one cache line. */
#define EFA_ASSERT_GROUP_IN_CACHELINE(type, group, first)			\
	EFA_ASSERT_GROUP_FIRST_MEMBER(type, group, first);			\
	EFA_STRUCT_CHECK(EFA_CACHELINE_OF(EFA_GROUP_START(type, first)) ==	\
			 EFA_CACHELINE_OF(EFA_GROUP_STOP(type, group) - 1),	\
			 #type " group " #group " must be in one cache line")

/**
 * The whole group, whose first member is first, spans at most n cache
 * lines.
 */
#define EFA_ASSERT_GROUP_MAX_CACHELINES(type, group, first, n)			\
	EFA_ASSERT_GROUP_FIRST_MEMBER(type, group, first);			\
	EFA_STRUCT_CHECK(EFA_CACHELINE_OF(EFA_GROUP_STOP(type, group) - 1) -	\
			 EFA_CACHELINE_OF(EFA_GROUP_START(type, first)) < (n),	\
			 #type " group " #group " must fit in " #n " cache lines")

/**
 * The fast path fits in n cache lines. It ends where the last fast path
 * group ends, the fields after that group are the slow path and are not
 * checked. A new fast path field that fits in the line it lands on passes.
 * One that adds a cache line fails.
 */
#define EFA_ASSERT_FAST_PATH_MAX_CACHELINES(type, last_group, n)		\
	EFA_STRUCT_CHECK((EFA_GROUP_STOP(type, last_group) +			\
			  EFA_CACHELINE_SIZE - 1) / EFA_CACHELINE_SIZE <= (n),	\
			 #type " fast path must fit in " #n " cache lines")

#endif
