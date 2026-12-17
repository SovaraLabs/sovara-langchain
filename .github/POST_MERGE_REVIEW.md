# Post-merge review

Every change to `main` needs an approving review from a maintainer other than
its author. Repository administrators can merge without one. When a change
reaches `main` without an independent approval, the
[post-merge review workflow](workflows/post-merge-review.yaml) opens an issue so
that another maintainer reviews it after the merge. This is the compensating
control for SOC 2 / ISO 27001 segregation of duties and emergency change
management.

The workflow stays enabled. Disabling it, or closing review issues outside it,
needs a decision recorded by management.

## Pull requests from contractors

A pull request written by a contractor is merged only after a maintainer other
than its author has approved it, and never while a review requests changes.
Administrators do not use the review bypass for contractor pull requests;
post-merge review does not replace that approval.

## What opens an issue

On every push to `main`, the workflow finds the pull request for each pushed
commit. It opens an issue titled `Post-merge review: PR #<number>`, labelled
`post-merge-review`, unless a maintainer with write access other than the author
has approved the pull request (each reviewer's latest decisive review counts).

A daily run checks pull requests merged and commits pushed to `main` in the last
three days, so a missed or failed push run is caught the next day. A commit that
still has no pull request then opens `Post-merge review: commit <sha>`; its
author, committer and pusher cannot review it.

The issue is assigned to a maintainer from `POST_MERGE_REVIEWERS` in the
workflow, never the author and, when possible, not the person who merged it.
Change that list through a pull request.

## Completing a review

A maintainer with write, maintain or admin access who is not the author reviews
the merged change and records it in one of two ways:

- approve the pull request on GitHub (reviews can be submitted after merge), or
- comment on the issue with a comment that starts with `Reviewed`, followed by
  any notes, for example `Reviewed. Checked the migration and rollback path.`

A `Reviewed` comment closes the issue immediately. Approvals are picked up by
the daily run. Comments from the author, bots or accounts without write access
do not count. Only the workflow closes review issues: an issue closed by hand
is reopened, also by later runs, and a removed `post-merge-review` label is
restored. Problems found
in review become their own issue or pull request.

Review within 5 business days. A pull request labelled `emergency` gets the
`emergency` label on its issue and must be reviewed within 2 business days, as
the emergency change procedure requires.

## Records

The review record is the workflow's closing comment on each issue, which names
the reviewer and links the approval or `Reviewed` comment. Open issues labelled
`post-merge-review` are the outstanding reviews. Auditors can sample both with:

```bash
gh issue list --label post-merge-review --state all --limit 1000
```

## Backfill

To open issues for earlier merges, run the workflow manually with `since` and
`until` dates. `dry_run` defaults to `true` and only logs what would be opened
or closed; rerun with `dry_run` unchecked to create the issues. Backfill one
month at a time: GitHub search returns at most 1,000 pull requests per run, and
the workflow opens about one issue per second. Run backfills at quiet times,
because they use the same API rate limit as other workflows.

To reconcile for an audit, run a dry-run backfill over the audit period. Its log
lists every merged pull request that has neither an independent approval nor a
review issue; it should list none.
