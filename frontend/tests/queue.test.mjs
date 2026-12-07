import assert from 'node:assert/strict'
import { after, beforeEach, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createPinia, setActivePinia } from 'pinia'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  server: { middlewareMode: true, watch: null, hmr: false },
})
const { reorderIdsByMove, useJobsStore } = await server.ssrLoadModule('/src/stores/jobs.ts')
const { ApiError } = await server.ssrLoadModule('/src/api/client.ts')

const originalFetch = globalThis.fetch
const originalWindow = globalThis.window
const originalEventSource = globalThis.EventSource
const streams = []

class FakeEventSource {
  constructor(url) {
    this.url = url
    this.closed = false
    streams.push(this)
  }
  addEventListener() {}
  close() {
    this.closed = true
  }
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function json(value, status = 200) {
  return new Response(JSON.stringify(value), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function queuedJob(id, queuePosition, createdAt = '2026-01-01T00:00:00Z') {
  return {
    id,
    runId: `run_${id}`,
    trainerId: 'flux.lora',
    name: id,
    state: 'queued',
    queuePosition,
    command: ['python', 'train.py'],
    createdAt,
  }
}

beforeEach(() => {
  setActivePinia(createPinia())
  streams.length = 0
  globalThis.EventSource = FakeEventSource
  globalThis.window = {
    setTimeout: () => 1,
    clearTimeout: () => {},
  }
  globalThis.fetch = (url) => {
    throw new Error(`Unexpected request: ${url}`)
  }
})

after(async () => {
  await server.close()
  globalThis.fetch = originalFetch
  globalThis.window = originalWindow
  globalThis.EventSource = originalEventSource
})

test('reorderIdsByMove rearranges ids across arbitrary positions', () => {
  const ids = ['a', 'b', 'c', 'd']
  assert.deepEqual(reorderIdsByMove(ids, 'c', 0), ['c', 'a', 'b', 'd'])
  assert.deepEqual(reorderIdsByMove(ids, 'a', 3), ['b', 'c', 'd', 'a'])
  assert.deepEqual(reorderIdsByMove(ids, 'b', 99), ['a', 'c', 'd', 'b'])
  assert.deepEqual(reorderIdsByMove(ids, 'missing', 0), ['a', 'b', 'c', 'd'])
  assert.deepEqual(reorderIdsByMove(ids, 'b', 1), ['a', 'b', 'c', 'd'])
})

test('queuedJobs sorts by queuePosition with createdAt fallback', () => {
  const jobs = useJobsStore()
  jobs.jobs = [
    { ...queuedJob('q3', 3, '2026-01-01T00:01:00Z') },
    { id: 'run1', runId: 'r1', trainerId: 'flux.lora', state: 'running', command: [], createdAt: '2026-01-01T00:00:00Z' },
    { ...queuedJob('q1', 1, '2026-01-01T00:03:00Z') },
    { ...queuedJob('q_nopos', undefined, '2026-01-01T00:02:00Z') },
    { ...queuedJob('q2', 2, '2026-01-01T00:00:30Z') },
  ]
  assert.deepEqual(
    jobs.queuedJobs.map((item) => item.id),
    ['q1', 'q2', 'q3', 'q_nopos'],
  )
})

test('reorderQueue applies optimistic order, guards stale responses, and commits server order', async () => {
  const firstReq = deferred()
  const secondReq = deferred()
  let calls = 0

  globalThis.fetch = (url, init) => {
    if (url === '/api/v2/jobs/queue' && init?.method === 'PUT') {
      calls += 1
      return calls === 1 ? firstReq.promise : secondReq.promise
    }
    throw new Error(`Unexpected request: ${url}`)
  }

  const jobs = useJobsStore()
  jobs.jobs = [queuedJob('a', 1), queuedJob('b', 2), queuedJob('c', 3)]
  jobs.selectedJobId = 'c'
  jobs.selectedJob = { ...jobs.jobs[2] }

  const p1 = jobs.moveQueuedJobToTop('c')
  assert.deepEqual(jobs.queuedJobs.map((j) => [j.id, j.queuePosition]), [
    ['c', 1],
    ['a', 2],
    ['b', 3],
  ])
  assert.equal(jobs.selectedJob.queuePosition, 1)

  const p2 = jobs.moveQueuedJobBy('b', -1) // [c, b, a]
  assert.deepEqual(jobs.queuedJobs.map((j) => [j.id, j.queuePosition]), [
    ['c', 1],
    ['b', 2],
    ['a', 3],
  ])

  // Older response resolves first with [c, a, b] -> must be ignored because reorderVersion advanced
  firstReq.resolve(json({ jobs: [queuedJob('c', 1), queuedJob('a', 2), queuedJob('b', 3)] }))
  await p1
  assert.deepEqual(jobs.queuedJobs.map((j) => j.id), ['c', 'b', 'a'])
  assert.equal(jobs.reordering, true)

  // Latest response resolves
  secondReq.resolve(json({ jobs: [queuedJob('c', 1), queuedJob('b', 2), queuedJob('a', 3)] }))
  await p2
  assert.equal(jobs.reordering, false)
  assert.deepEqual(jobs.queuedJobs.map((j) => [j.id, j.queuePosition]), [
    ['c', 1],
    ['b', 2],
    ['a', 3],
  ])
})

test('reorderQueue rolls back on failure and refreshes jobs on 409 conflict', async () => {
  let listRefreshed = false
  globalThis.fetch = (url, init) => {
    if (url === '/api/v2/jobs/queue' && init?.method === 'PUT') {
      return Promise.resolve(json({ detail: 'none of the specified jobs are currently queued' }, 409))
    }
    if (url.startsWith('/api/v2/jobs?')) {
      listRefreshed = true
      return Promise.resolve(json({ jobs: [queuedJob('b', 1)] }))
    }
    throw new Error(`Unexpected request: ${url}`)
  }

  const jobs = useJobsStore()
  jobs.jobs = [queuedJob('a', 1), queuedJob('b', 2)]
  const result = await jobs.reorderQueue(['b', 'a'])
  assert.equal(result, null)
  assert.match(jobs.error, /none of the specified jobs/)
  await new Promise((resolve) => setImmediate(resolve))
  assert.equal(listRefreshed, true)
  assert.deepEqual(jobs.jobs.map((j) => j.id), ['b'])
})

test('terminateJob immediately terminates a queued job, closes active SSE, and renumbers queue', async () => {
  globalThis.fetch = (url, init) => {
    if (url === '/api/v2/jobs/b/terminate' && init?.method === 'POST') {
      return Promise.resolve(
        json({
          ...queuedJob('b', undefined),
          state: 'terminated',
          endedAt: '2026-01-01T00:05:00Z',
        }),
      )
    }
    if (url.startsWith('/api/v2/jobs/b/logs')) {
      return Promise.resolve(json({ jobId: 'b', cursor: 0, lines: ['[runner] queued job terminated before process start'] }))
    }
    throw new Error(`Unexpected request: ${url}`)
  }

  const jobs = useJobsStore()
  jobs.jobs = [
    { id: 'run_0', runId: 'r0', trainerId: 'flux.lora', state: 'running', command: [], createdAt: '2026-01-01T00:00:00Z' },
    queuedJob('a', 1),
    queuedJob('b', 2),
    queuedJob('c', 3),
  ]
  jobs.selectedJobId = 'b'
  jobs.selectedJob = { ...jobs.jobs[2] }
  jobs.connectStream('b')
  assert.equal(streams.length, 1)
  assert.equal(streams[0].closed, false)

  const terminated = await jobs.terminateJob('b')
  assert.equal(terminated?.state, 'terminated')
  assert.equal(jobs.selectedJob?.state, 'terminated')
  assert.equal(streams[0].closed, true)
  assert.equal(jobs.streamStatus, 'ended')
  assert.deepEqual(
    jobs.queuedJobs.map((j) => [j.id, j.queuePosition]),
    [
      ['a', 1],
      ['c', 2],
    ],
  )
  assert.equal(jobs.terminating, false)
  assert.equal(jobs.isTerminatingJob('b'), false)
})
