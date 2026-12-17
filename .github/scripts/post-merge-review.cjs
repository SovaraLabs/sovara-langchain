// Opens a post-merge review issue for every change that reached main without an
// approving review from an independent maintainer, and closes the issue once
// that review is recorded. Process: .github/POST_MERGE_REVIEW.md.
//
// Logs carry PR and issue numbers, short SHAs and counts only.

const LABEL = 'post-merge-review';
const EMERGENCY_LABEL = 'emergency';
const BOT = 'github-actions[bot]';
const REVIEWED = /^\s*reviewed\b(?!\?)/i;
const PR_MARKER = /<!-- post-merge-review pr=(\d+) -->/;
const COMMIT_MARKER = /<!-- post-merge-review commit=([0-9a-f]{40}) excluded=(\S*) -->/;
const PR_TITLE = /^Post-merge review: PR #(\d+)$/;
const COMMIT_TITLE = /^Post-merge review: commit ([0-9a-f]{7})$/;
const WRITE_ROLES = new Set(['admin', 'maintain', 'write']);
const HEAL_DAYS = 3;

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
const day = (date) => date.toISOString().slice(0, 10);

module.exports = async ({ github, context, core }) => {
  const repo = context.repo;
  const reviewers = process.env.POST_MERGE_REVIEWERS.split(',').map((login) => login.trim()).filter(Boolean);
  const dryRun = process.env.DRY_RUN === 'true';
  const permissions = new Map();
  const checked = new Set();
  let issueCache;
  let labelReady = false;

  const prTitle = (number) => `Post-merge review: PR #${number}`;
  const commitTitle = (sha) => `Post-merge review: commit ${sha.slice(0, 7)}`;

  // What a review issue refers to, read only from issues this workflow opened
  // and only when the hidden marker agrees with the title.
  function subjectOf(issue) {
    if (!issue.user || issue.user.login !== BOT) return undefined;
    const body = issue.body || '';
    const pr = body.match(PR_MARKER);
    const prTitleMatch = issue.title.match(PR_TITLE);
    if (pr && prTitleMatch && pr[1] === prTitleMatch[1]) return { pr: Number(pr[1]) };
    const commit = body.match(COMMIT_MARKER);
    const commitTitleMatch = issue.title.match(COMMIT_TITLE);
    if (commit && commitTitleMatch && commit[1].startsWith(commitTitleMatch[1])) {
      return { sha: commit[1], excluded: commit[2].split(',').filter(Boolean) };
    }
    return undefined;
  }

  // Bot-opened issues that are, or were, review issues, even if edited.
  function isReviewIssue(issue, removedLabel) {
    if (!issue.user || issue.user.login !== BOT) return false;
    return issue.title.startsWith('Post-merge review: ') || /<!-- post-merge-review /.test(issue.body || '')
      || (issue.labels || []).some((label) => label.name === LABEL) || removedLabel === LABEL;
  }

  async function reopen(issueNumber, why) {
    core.info(`${dryRun ? 'dry run: would reopen' : 'reopening'} issue #${issueNumber}: ${why}`);
    if (dryRun) return;
    await github.rest.issues.update({ ...repo, issue_number: issueNumber, state: 'open' });
    await github.rest.issues.createComment({
      ...repo, issue_number: issueNumber,
      body: 'Reopened: post-merge review issues close only when a review is recorded. '
        + 'Approve the pull request or comment `Reviewed` with any notes.',
    });
  }

  async function canWrite(user) {
    if (!user || user.type === 'Bot') return false;
    if (!permissions.has(user.login)) {
      const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ ...repo, username: user.login })
        .catch((error) => { if (error.status === 404) return { data: {} }; throw error; });
      permissions.set(user.login, WRITE_ROLES.has(data.role_name));
    }
    return permissions.get(user.login);
  }

  async function issuesByTitle() {
    if (!issueCache) {
      const issues = await github.paginate(github.rest.issues.listForRepo, {
        ...repo, labels: LABEL, state: 'all', per_page: 100,
      });
      issueCache = new Map(issues.filter((issue) => !issue.pull_request).map((issue) => [issue.title, issue]));
    }
    return issueCache;
  }

  // Issues another run created after this run listed them.
  async function createdSinceListing(title) {
    const { data } = await github.rest.issues.listForRepo({
      ...repo, labels: LABEL, state: 'all', sort: 'created', direction: 'desc', per_page: 50,
    });
    return data.find((issue) => issue.title === title);
  }

  // Independent approvers: each reviewer's latest decisive review is APPROVED,
  // the reviewer is not the author, and has write access.
  async function approvers(number, author) {
    const reviews = await github.paginate(github.rest.pulls.listReviews, { ...repo, pull_number: number, per_page: 100 });
    const latest = new Map();
    for (const review of reviews) {
      if (review.user && !['COMMENTED', 'PENDING'].includes(review.state)) latest.set(review.user.login, review);
    }
    const approved = [];
    for (const [login, review] of latest) {
      if (review.state === 'APPROVED' && login !== author && await canWrite(review.user)) approved.push(login);
    }
    return approved;
  }

  function pickReviewer(seed, excluded, avoid = []) {
    const eligible = reviewers.filter((login) => !excluded.includes(login));
    const preferred = eligible.filter((login) => !avoid.includes(login));
    const pool = preferred.length ? preferred : eligible;
    return pool.length ? pool[seed % pool.length] : undefined;
  }

  async function closeIssue(issue, note) {
    if (dryRun) {
      core.info(`dry run: would close issue #${issue.number}`);
      return;
    }
    await github.rest.issues.createComment({ ...repo, issue_number: issue.number, body: note });
    await github.rest.issues.update({ ...repo, issue_number: issue.number, state: 'closed', state_reason: 'completed' });
    core.info(`closed issue #${issue.number}`);
  }

  async function openIssue({ title, body, assignee, labels }) {
    const existing = (await issuesByTitle()).get(title);
    if (existing) {
      core.info(`issue #${existing.number} already ${existing.state}`);
      return;
    }
    if (dryRun) {
      core.info(`dry run: would open "${title}" assigned to ${assignee ?? 'nobody'}`);
      return;
    }
    const raced = await createdSinceListing(title);
    if (raced) {
      (await issuesByTitle()).set(title, raced);
      core.info(`issue #${raced.number} already ${raced.state}`);
      return;
    }
    if (!labelReady) {
      await github.rest.issues.createLabel({
        ...repo, name: LABEL, color: 'd93f0b', description: 'Merged without independent approval; needs a post-merge review',
      }).catch((error) => { if (error.status !== 422) throw error; });
      labelReady = true;
    }
    const { data: issue } = await github.rest.issues.create({
      ...repo, title, body, labels, assignees: assignee ? [assignee] : [],
    });
    (await issuesByTitle()).set(title, issue);
    core.info(`opened issue #${issue.number}`);
    // Stay under GitHub's secondary rate limit for content creation during backfills.
    await sleep(1000);
  }

  async function checkPr(number) {
    if (checked.has(number)) return;
    checked.add(number);
    const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: number });
    if (!pr.merged_at || pr.base.ref !== 'main') return;
    const author = pr.user.login;
    const title = prTitle(pr.number);
    const approvedBy = await approvers(pr.number, author);
    const existing = (await issuesByTitle()).get(title);
    if (approvedBy.length) {
      if (existing && existing.state === 'open') {
        await closeIssue(existing, `Post-merge review recorded: approved on the pull request by @${approvedBy.join(', @')}.`);
      }
      return;
    }
    // Without an approval, a closed issue must have been closed by this workflow.
    if (existing && existing.state === 'closed') {
      const { data: issue } = await github.rest.issues.get({ ...repo, issue_number: existing.number });
      if (!issue.closed_by || issue.closed_by.login !== BOT) await reopen(issue.number, 'closed without a recorded review');
      return;
    }
    const merger = pr.merged_by ? pr.merged_by.login : undefined;
    const emergency = pr.labels.some((label) => label.name === EMERGENCY_LABEL);
    const assignee = pickReviewer(pr.number, [author], [merger]);
    await openIssue({
      title,
      labels: emergency ? [LABEL, EMERGENCY_LABEL] : [LABEL],
      assignee,
      body: [
        `<!-- post-merge-review pr=${pr.number} -->`,
        `#${pr.number} was merged to \`main\`${merger ? ` by @${merger}` : ''} on ${pr.merged_at.slice(0, 10)} `
          + `without an approving review from a maintainer other than its author (@${author}).`,
        '',
        `${assignee ? `@${assignee}, please` : 'Please'} review the merged change (merge commit ${pr.merge_commit_sha}) `
          + `within ${emergency ? '2 business days (emergency change)' : '5 business days'}. Record the review in either way:`,
        '',
        '- approve the pull request on GitHub, or',
        '- comment on this issue with a comment that starts with `Reviewed`, followed by any notes.',
        '',
        'Only a maintainer with write access who is not the PR author can complete the review. '
          + 'This issue closes automatically once it is recorded. Open a follow-up issue or PR for anything that needs fixing.',
      ].join('\n'),
    });
  }

  // People who may not review a direct commit: its author and committer, plus
  // whoever pushed it when known.
  async function commitExclusions(sha, extra) {
    const { data: commit } = await github.rest.repos.getCommit({ ...repo, ref: sha });
    return [...new Set([...extra, commit.author && commit.author.login, commit.committer && commit.committer.login])]
      .filter((login) => login && login !== 'web-flow');
  }

  async function pusherOf(sha) {
    const { data } = await github.request('GET /repos/{owner}/{repo}/activity', {
      ...repo, ref: 'refs/heads/main', activity_type: 'push', time_period: 'week', per_page: 100,
    });
    const push = data.find((activity) => activity.after === sha);
    return push && push.actor ? push.actor.login : undefined;
  }

  async function checkDirectCommit(sha) {
    const pusher = await pusherOf(sha);
    const excluded = await commitExclusions(sha, [pusher]);
    await openIssue({
      title: commitTitle(sha),
      labels: [LABEL],
      assignee: pickReviewer(parseInt(sha.slice(0, 6), 16), excluded),
      body: [
        `<!-- post-merge-review commit=${sha} excluded=${excluded.join(',')} -->`,
        `Commit ${sha} was pushed to \`main\`${pusher ? ` by @${pusher}` : ''} without a pull request.`,
        '',
        'Please review it within 5 business days by commenting on this issue with a comment that starts with `Reviewed`, '
          + `followed by any notes. Only a maintainer with write access who is not ${excluded.map((l) => `@${l}`).join(', ') || 'the author'} `
          + 'can complete the review.',
      ].join('\n'),
    });
  }

  // The commit-to-PR index is eventually consistent; retry, then fall back to
  // the PR number GitHub writes into squash and merge commit messages.
  async function prNumbersFor(sha, message, attempts) {
    for (let attempt = 0; attempt < attempts; attempt++) {
      if (attempt) await sleep(2000 * 2 ** (attempt - 1));
      const { data: prs } = await github.rest.repos.listPullRequestsAssociatedWithCommit({ ...repo, commit_sha: sha });
      const merged = prs.filter((pr) => pr.merged_at && pr.base.ref === 'main').map((pr) => pr.number);
      if (merged.length) return merged;
    }
    const subject = message.split('\n')[0];
    const match = subject.match(/\(#(\d+)\)$/) || subject.match(/^Merge pull request #(\d+) /);
    if (!match) return [];
    const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: Number(match[1]) });
    return pr.merged_at && pr.base.ref === 'main' && pr.merge_commit_sha === sha ? [pr.number] : [];
  }

  // Commits without a PR are left to the daily run, by which time the
  // commit-to-PR index has caught up (rebase merges rely on it).
  async function onPush() {
    for (const commit of context.payload.commits) {
      const numbers = await prNumbersFor(commit.id, commit.message, 4);
      if (!numbers.length) core.info(`commit ${commit.id.slice(0, 7)} has no PR yet; the daily run re-checks it`);
      for (const number of numbers) await checkPr(number);
    }
  }

  async function onComment() {
    const { issue, comment } = context.payload;
    if (issue.state !== 'open' || !REVIEWED.test(comment.body) || comment.user.type === 'Bot') return;
    if (!isReviewIssue(issue)) return;
    const subject = subjectOf(issue);
    if (!subject) {
      core.info(`issue #${issue.number} looks tampered with; its title or marker no longer match`);
      return;
    }
    let excluded;
    if (subject.pr) {
      const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: subject.pr });
      excluded = [pr.user.login];
    } else {
      excluded = await commitExclusions(subject.sha, [...subject.excluded, await pusherOf(subject.sha)]);
    }
    if (excluded.includes(comment.user.login) || !await canWrite(comment.user)) {
      core.info(`comment on issue #${issue.number} does not count as an independent review`);
      return;
    }
    await closeIssue(issue, `Post-merge review recorded by @${comment.user.login}: ${comment.html_url}`);
  }

  // Only this workflow closes review issues or removes their label.
  async function onIssueEvent() {
    const { action, issue, sender, label } = context.payload;
    if (sender.login === BOT || !isReviewIssue(issue, label && label.name)) return;
    if (!subjectOf(issue)) core.info(`issue #${issue.number} looks tampered with; its title or marker no longer match`);
    if (action === 'unlabeled' && label && label.name === LABEL) {
      core.info(`restoring label on issue #${issue.number}`);
      if (!dryRun) await github.rest.issues.addLabels({ ...repo, issue_number: issue.number, labels: [LABEL] });
    } else if (action === 'closed') {
      await reopen(issue.number, 'closed outside the workflow');
    }
  }

  // Closes open PR issues whose PR has since been approved. One GraphQL query
  // per 50 issues finds the PRs with any approval; only those are checked in full.
  async function sweepOpenIssues() {
    const open = [...(await issuesByTitle()).values()]
      .filter((issue) => issue.state === 'open')
      .map(subjectOf)
      .filter((subject) => subject && subject.pr && !checked.has(subject.pr))
      .map((subject) => subject.pr);
    for (let start = 0; start < open.length; start += 50) {
      const batch = open.slice(start, start + 50);
      const fields = batch.map((number) => `pr${number}: pullRequest(number: ${number}) { reviews(states: APPROVED) { totalCount } }`);
      const result = await github.graphql(
        `query($owner: String!, $repo: String!) { repository(owner: $owner, name: $repo) { ${fields.join(' ')} } }`,
        { owner: repo.owner, repo: repo.repo },
      );
      for (const number of batch) {
        const pr = result.repository[`pr${number}`];
        if (pr && pr.reviews.totalCount) await checkPr(number);
      }
    }
  }

  async function backfill(since, until) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(since) || !/^\d{4}-\d{2}-\d{2}$/.test(until)) {
      throw new Error('since and until must be YYYY-MM-DD');
    }
    const found = await github.paginate(github.rest.search.issuesAndPullRequests, {
      q: `repo:${repo.owner}/${repo.repo} is:pr is:merged base:main merged:${since}..${until}`, per_page: 100,
    });
    core.info(`backfill ${since}..${until}: ${found.length} merged PRs`);
    for (const item of found) await checkPr(item.number);
  }

  async function checkRecentCommits(since) {
    const commits = await github.paginate(github.rest.repos.listCommits, {
      ...repo, sha: 'main', since: `${since}T00:00:00Z`, per_page: 100,
    });
    // Leave the newest commits to the next run, while the commit-to-PR index catches up.
    const settled = Date.now() - 60 * 60 * 1000;
    for (const commit of commits.filter((candidate) => Date.parse(candidate.commit.committer.date) < settled)) {
      const numbers = await prNumbersFor(commit.sha, commit.commit.message, 1);
      if (!numbers.length) await checkDirectCommit(commit.sha);
    }
  }

  switch (context.eventName) {
    case 'push':
      await onPush();
      break;
    case 'issue_comment':
      await onComment();
      break;
    case 'issues':
      await onIssueEvent();
      break;
    case 'schedule': {
      const now = new Date();
      const since = day(new Date(now - HEAL_DAYS * 86400000));
      await backfill(since, day(now));
      await checkRecentCommits(since);
      await sweepOpenIssues();
      break;
    }
    case 'workflow_dispatch':
      await backfill(context.payload.inputs.since, context.payload.inputs.until);
      break;
    default:
      core.info(`ignoring ${context.eventName}`);
  }
};
