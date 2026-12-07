import { defineStore } from 'pinia'

import { apiClient } from '@/api/client'
import type {
  TrainingProfile,
  TrainingProfileCreateRequest,
  TrainingProfileSummary,
  TrainingProfileUpdateRequest,
} from '@/api/types'

function toSummary(profile: TrainingProfile): TrainingProfileSummary {
  return {
    id: profile.id,
    name: profile.name,
    description: profile.description,
    trainerId: profile.trainerId,
    outputName: profile.outputName,
    manifestHash: profile.manifestHash,
    createdAt: profile.createdAt,
    updatedAt: profile.updatedAt,
  }
}

export const useProfilesStore = defineStore('profiles', {
  state: () => ({
    profiles: [] as TrainingProfileSummary[],
    activeProfileId: '',
    loading: false,
    saving: false,
    error: '',
  }),
  getters: {
    activeProfile(state): TrainingProfileSummary | undefined {
      return state.profiles.find((item) => item.id === state.activeProfileId)
    },
    forTrainer: (state) => (trainerId: string) =>
      state.profiles.filter((item) => item.trainerId === trainerId),
  },
  actions: {
    upsertSummary(summary: TrainingProfileSummary) {
      const next = this.profiles.filter((item) => item.id !== summary.id)
      next.unshift(summary)
      next.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt) || b.id.localeCompare(a.id))
      this.profiles = next
    },

    async loadProfiles(trainerId?: string) {
      this.loading = true
      this.error = ''
      try {
        const response = await apiClient.listProfiles(trainerId)
        this.profiles = response.profiles
        if (this.activeProfileId && !this.profiles.some((item) => item.id === this.activeProfileId)) {
          this.activeProfileId = ''
        }
        return response.profiles
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error)
        return null
      } finally {
        this.loading = false
      }
    },

    async fetchProfile(profileId: string): Promise<TrainingProfile | null> {
      this.error = ''
      try {
        return await apiClient.getProfile(profileId)
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error)
        return null
      }
    },

    async saveProfile(payload: TrainingProfileCreateRequest): Promise<TrainingProfile | null> {
      this.saving = true
      this.error = ''
      try {
        const created = await apiClient.createProfile(payload)
        this.upsertSummary(toSummary(created))
        this.activeProfileId = created.id
        return created
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error)
        return null
      } finally {
        this.saving = false
      }
    },

    async updateProfile(
      profileId: string,
      payload: TrainingProfileUpdateRequest,
    ): Promise<TrainingProfile | null> {
      this.saving = true
      this.error = ''
      try {
        const updated = await apiClient.updateProfile(profileId, payload)
        this.upsertSummary(toSummary(updated))
        this.activeProfileId = updated.id
        return updated
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error)
        return null
      } finally {
        this.saving = false
      }
    },

    async deleteProfile(profileId: string): Promise<boolean> {
      this.error = ''
      try {
        await apiClient.deleteProfile(profileId)
        this.profiles = this.profiles.filter((item) => item.id !== profileId)
        if (this.activeProfileId === profileId) {
          this.activeProfileId = ''
        }
        return true
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error)
        return false
      }
    },
  },
})
