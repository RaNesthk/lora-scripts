import { defineStore } from 'pinia'

import { ApiError, apiClient, openJobEvents } from '@/api/client'
import type { JobRecord, JobStartResult, JobState, TrainDraft } from '@/api/types'

const TERMINAL_STATES: JobState[] = ['succeeded', 'failed', 'terminated', 'canceled']
const MAX_STATIC_LOG_TAIL = 5000
const MAX_LIVE_LOG_LINES = 8000

export type JobStreamStatus = 'connecting' | 'live' | 'disconnected' | 'ended'

// EventSource is non-serializable, so it lives outside the reactive store.
let activeEvents: EventSource | null = null
let activeJobId = ''
let selectionVersion = 0
let reorderVersion = 0

export function reorderIdsByMove(orderedIds: string[], jobId: string, targetIndex: number): string[] {
  const currentIndex = orderedIds.indexOf(jobId)
  if (currentIndex < 0 || orderedIds.length <= 1) return [...orderedIds]
  const clampedIndex = Math.max(0, Math.min(orderedIds.length - 1, Math.trunc(targetIndex)))
  if (clampedIndex === currentIndex) return [...orderedIds]
  const next = [...orderedIds]
  const [item] = next.splice(currentIndex, 1)
  next.splice(clampedIndex, 0, item)
  return next
}

function isTerminal(state?: JobState) {
  return !!state && TERMINAL_STATES.includes(state)
}

function eventTimestamp() {
  return new Date().toISOString()
}

export const useJobsStore = defineStore('jobs', {
  state: () => ({
    jobs: [] as JobRecord[],
    selectedJobId: '',
    selectedJob: null as JobRecord | null,
    logLines: [] as string[],
    streaming: false,
    streamStatus: 'disconnected' as JobStreamStatus,
    lastEventAt: '',
    streamError: '',
    listRefreshError: '',
    lastListLoadedAt: '',
    loading: false,
    starting: false,
    reordering: false,
    terminating: false,
    terminatingJobIds: [] as string[],
    error: '',
    startResult: null as JobStartResult | null,
  }),
  getters: {
    selectedJobFromList(state) {
      return state.jobs.find((job) => job.id === state.selectedJobId) || state.selectedJob
    },
    queuedJobs(state): JobRecord[] {
      return state.jobs
        .filter((job) => job.state === 'queued')
        .slice()
        .sort((left, right) => {
          const leftPos = left.queuePosition ?? Number.MAX_SAFE_INTEGER
          const rightPos = right.queuePosition ?? Number.MAX_SAFE_INTEGER
          if (leftPos !== rightPos) return leftPos - rightPos
          const createdDiff = (left.createdAt || '').localeCompare(right.createdAt || '')
          if (createdDiff !== 0) return createdDiff
          return left.id.localeCompare(right.id)
        })
    },
    isTerminatingJob: (state) => (jobId: string) => state.terminatingJobIds.includes(jobId),
  },
  actions: {
    async loadJobs(options: { silent?: boolean } = {}) {
      const silent = options.silent ?? false
      const version = selectionVersion
      if (!silent) {
        this.loading = true
        this.error = ''
      }
      this.listRefreshError = ''
      try {
        const data = await apiClient.listJobs()
        this.jobs = data.jobs
        this.lastListLoadedAt = eventTimestamp()
        if (version !== selectionVersion) return
        if (!this.selectedJobId && data.jobs.length > 0) {
          await this.selectJob(data.jobs[0].id)
          return
        }

        const selectedJob = data.jobs.find((job) => job.id === this.selectedJobId)
        if (selectedJob) this.selectedJob = selectedJob
        if (selectedJob && isTerminal(selectedJob.state) && this.streamStatus !== 'ended') {
          this.disconnect('ended')
          this.streamError = ''
          void this.loadStaticLogs(selectedJob.id)
        }
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error)
        if (silent && this.jobs.length > 0) {
          this.listRefreshError = `任务列表刷新失败，正在显示上次结果：${message}`
        } else {
          this.error = message
        }
      } finally {
        if (!silent) this.loading = false
      }
    },

    async selectJob(jobId: string) {
      if (!jobId) {
        this.disconnect('disconnected')
        this.selectedJobId = ''
        this.selectedJob = null
        this.logLines = []
        this.lastEventAt = ''
        this.streamError = ''
        return
      }
      if (jobId === this.selectedJobId && activeEvents && activeJobId === jobId) {
        return
      }
      if (
        jobId === this.selectedJobId &&
        this.selectedJob?.id === jobId &&
        isTerminal(this.selectedJob.state)
      ) {
        this.disconnect('ended')
        this.streamError = ''
        if (this.logLines.length === 0) await this.loadStaticLogs(jobId)
        return
      }

      this.disconnect('disconnected')
      const currentSelectionVersion = selectionVersion
      this.selectedJobId = jobId
      this.selectedJob = null
      this.logLines = []
      this.error = ''
      this.lastEventAt = ''
      this.streamError = ''

      try {
        const selectedJob = await apiClient.getJob(jobId)
        if (currentSelectionVersion !== selectionVersion || this.selectedJobId !== jobId) return
        this.selectedJob = selectedJob
      } catch (error) {
        if (currentSelectionVersion === selectionVersion && this.selectedJobId === jobId) {
          this.error = error instanceof Error ? error.message : String(error)
        }
        return
      }

      if (isTerminal(this.selectedJob.state)) {
        this.disconnect('ended')
        await this.loadStaticLogs(jobId)
      } else {
        this.connectStream(jobId)
      }
    },

    async loadStaticLogs(jobId: string) {
      const version = selectionVersion
      try {
        const logs = await apiClient.getJobLogs(jobId, MAX_STATIC_LOG_TAIL)
        if (version === selectionVersion && this.selectedJobId === jobId) this.logLines = logs.lines
      } catch (error) {
        if (version === selectionVersion && this.selectedJobId === jobId) {
          this.error = error instanceof Error ? error.message : String(error)
        }
      }
    },

    connectStream(jobId: string) {
      this.streaming = false
      this.streamStatus = 'connecting'
      this.streamError = ''
      activeJobId = jobId

      try {
        activeEvents = openJobEvents(jobId, {
          onOpen: () => {
            if (activeJobId !== jobId || this.selectedJobId !== jobId) return
            this.streaming = true
            this.streamStatus = 'live'
            this.streamError = ''
            this.lastEventAt = eventTimestamp()
          },
          onLog: (line) => {
            if (activeJobId !== jobId || this.selectedJobId !== jobId) return
            this.streaming = true
            this.streamStatus = 'live'
            this.streamError = ''
            this.lastEventAt = eventTimestamp()
            this.logLines.push(line)
            if (this.logLines.length > MAX_LIVE_LOG_LINES) {
              this.logLines.splice(0, this.logLines.length - MAX_LIVE_LOG_LINES)
            }
          },
          onState: (job) => {
            if (activeJobId !== jobId || this.selectedJobId !== jobId) return
            this.lastEventAt = eventTimestamp()
            this.patchJob(job)
            this.selectedJob = job
            if (isTerminal(job.state)) {
              // Close the stream before loading the authoritative log snapshot.
              // A terminal stream is complete, not disconnected.
              this.disconnect('ended')
              void this.loadStaticLogs(jobId)
              this.streamError = ''
              return
            }
            this.streaming = true
            this.streamStatus = 'live'
            this.streamError = ''
          },
          onError: () => {
            // The backend cannot resume from a cursor. Stop EventSource's
            // automatic reconnect (which would replay the entire log and
            // duplicate buffered lines) and retain a one-shot static snapshot.
            if (activeJobId === jobId && !isTerminal(this.selectedJob?.state)) {
              this.disconnect('disconnected')
              this.streamError = '实时日志连接已中断。重新连接时将从头加载日志。'
              void this.loadStaticLogs(jobId)
            }
          },
        })
      } catch (error) {
        activeEvents = null
        activeJobId = ''
        this.streaming = false
        this.streamStatus = 'disconnected'
        this.streamError = error instanceof Error ? error.message : String(error)
      }
    },

    disconnect(status?: JobStreamStatus) {
      selectionVersion += 1
      if (activeEvents) {
        activeEvents.close()
        activeEvents = null
      }
      activeJobId = ''
      this.streaming = false
      this.streamStatus = status ?? (isTerminal(this.selectedJob?.state) ? 'ended' : 'disconnected')
    },

    async reconnectSelectedJob() {
      const jobId = this.selectedJobId
      if (!jobId) return

      this.disconnect()
      const reconnectVersion = selectionVersion
      this.streamStatus = 'connecting'
      this.streamError = ''

      try {
        const job = await apiClient.getJob(jobId)
        if (reconnectVersion !== selectionVersion || this.selectedJobId !== jobId) return

        this.selectedJob = job
        this.patchJob(job)
        if (isTerminal(job.state)) {
          this.disconnect('ended')
          this.logLines = []
          await this.loadStaticLogs(jobId)
          return
        }

        // /events always replays from cursor 0. Clear the old buffer before
        // opening a replacement stream so replayed lines are not duplicated.
        this.logLines = []
        this.lastEventAt = ''
        this.connectStream(jobId)
      } catch (error) {
        if (reconnectVersion !== selectionVersion || this.selectedJobId !== jobId) return
        this.disconnect('disconnected')
        this.streamError = error instanceof Error ? error.message : String(error)
      }
    },

    patchJob(job: JobRecord) {
      const index = this.jobs.findIndex((item) => item.id === job.id)
      if (index >= 0) this.jobs[index] = job
    },

    async startJob(draft: TrainDraft) {
      this.starting = true
      this.error = ''
      this.startResult = null
      try {
        this.startResult = await apiClient.startJob(draft)
        if (this.startResult.job) {
          await this.loadJobs()
          await this.selectJob(this.startResult.job.id)
        }
      } catch (error) {
        if (error instanceof ApiError && error.body && typeof error.body === 'object') {
          const payload = error.body as Partial<JobStartResult>
          if (payload.compile) this.startResult = payload as JobStartResult
        }
        this.error = error instanceof Error ? error.message : String(error)
      } finally {
        this.starting = false
      }
      return this.startResult
    },

    syncLocalQueuePositions() {
      const ordered = this.queuedJobs
      ordered.forEach((job, index) => {
        const nextPosition = index + 1
        if (job.queuePosition !== nextPosition) {
          const updated = { ...job, queuePosition: nextPosition }
          this.patchJob(updated)
          if (this.selectedJob?.id === updated.id) {
            this.selectedJob = updated
          }
        }
      })
    },

    async terminateJob(jobId: string): Promise<JobRecord | null> {
      if (!jobId) return null
      if (!this.terminatingJobIds.includes(jobId)) {
        this.terminatingJobIds = [...this.terminatingJobIds, jobId]
      }
      this.terminating = this.terminatingJobIds.length > 0
      this.error = ''
      try {
        const terminatedJob = await apiClient.terminateJob(jobId)
        this.patchJob(terminatedJob)
        if (terminatedJob.state !== 'queued') {
          this.syncLocalQueuePositions()
        }
        if (this.selectedJobId === jobId) {
          this.selectedJob = terminatedJob
          if (isTerminal(terminatedJob.state)) {
            this.disconnect('ended')
            this.streamError = ''
            void this.loadStaticLogs(jobId)
          }
        }
        return terminatedJob
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error)
        return null
      } finally {
        this.terminatingJobIds = this.terminatingJobIds.filter((id) => id !== jobId)
        this.terminating = this.terminatingJobIds.length > 0
      }
    },

    async terminateSelectedJob() {
      if (!this.selectedJobId) return null
      return this.terminateJob(this.selectedJobId)
    },

    async reorderQueue(jobIds: string[]): Promise<JobRecord[] | null> {
      if (!jobIds.length) return null
      const version = ++reorderVersion
      const previousJobs = this.jobs.map((item) => ({ ...item }))
      const previousSelectedJob = this.selectedJob ? { ...this.selectedJob } : null

      this.reordering = true
      this.error = ''

      const requestedPositions = new Map<string, number>()
      jobIds.forEach((id, index) => {
        requestedPositions.set(id, index + 1)
      })
      let nextPos = jobIds.length + 1
      for (const item of this.queuedJobs) {
        if (!requestedPositions.has(item.id)) {
          requestedPositions.set(item.id, nextPos++)
        }
      }

      this.jobs = this.jobs.map((item) => {
        const pos = requestedPositions.get(item.id)
        if (pos !== undefined && item.state === 'queued') {
          return { ...item, queuePosition: pos }
        }
        return item
      })
      if (this.selectedJob && this.selectedJob.state === 'queued') {
        const pos = requestedPositions.get(this.selectedJob.id)
        if (pos !== undefined) {
          this.selectedJob = { ...this.selectedJob, queuePosition: pos }
        }
      }

      try {
        const response = await apiClient.reorderJobQueue(jobIds)
        if (version !== reorderVersion) return response.jobs
        const returnedIds = new Set(response.jobs.map((item) => item.id))
        this.jobs = this.jobs.map((item) => {
          if (item.state === 'queued' && !returnedIds.has(item.id) && item.queuePosition !== undefined) {
            const copy = { ...item }
            delete copy.queuePosition
            return copy
          }
          return item
        })
        for (const updated of response.jobs) {
          this.patchJob(updated)
          if (this.selectedJob?.id === updated.id) {
            this.selectedJob = updated
          }
        }
        return response.jobs
      } catch (error) {
        if (version === reorderVersion) {
          this.jobs = previousJobs
          if (previousSelectedJob && this.selectedJob?.id === previousSelectedJob.id) {
            this.selectedJob = previousSelectedJob
          }
          this.error = error instanceof Error ? error.message : String(error)
          if (error instanceof ApiError && error.status === 409) {
            void this.loadJobs({ silent: true })
          }
        }
        return null
      } finally {
        if (version === reorderVersion) {
          this.reordering = false
        }
      }
    },

    async moveQueuedJob(jobId: string, targetIndex: number): Promise<JobRecord[] | null> {
      const orderedIds = this.queuedJobs.map((item) => item.id)
      const nextIds = reorderIdsByMove(orderedIds, jobId, targetIndex)
      if (nextIds.every((id, idx) => id === orderedIds[idx])) return null
      return this.reorderQueue(nextIds)
    },

    async moveQueuedJobBy(jobId: string, delta: -1 | 1): Promise<JobRecord[] | null> {
      const orderedIds = this.queuedJobs.map((item) => item.id)
      const currentIndex = orderedIds.indexOf(jobId)
      if (currentIndex < 0) return null
      return this.moveQueuedJob(jobId, currentIndex + delta)
    },

    async moveQueuedJobToTop(jobId: string): Promise<JobRecord[] | null> {
      return this.moveQueuedJob(jobId, 0)
    },
  },
})
