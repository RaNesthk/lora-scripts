import assert from 'node:assert/strict'
import { after, beforeEach, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createPinia, setActivePinia } from 'pinia'
import { createServer } from 'vite'

const server = await createServer({
  root: fileURLToPath(new URL('..', import.meta.url)),
  server: { middlewareMode: true, watch: null, hmr: false },
})
const { useDraftStore } = await server.ssrLoadModule('/src/stores/draft.ts')
const { useProfilesStore } = await server.ssrLoadModule('/src/stores/profiles.ts')
const { apiClient } = await server.ssrLoadModule('/src/api/client.ts')

const originalStorage = globalThis.localStorage
const originalMethods = {
  listProfiles: apiClient.listProfiles,
  getProfile: apiClient.getProfile,
  createProfile: apiClient.createProfile,
  updateProfile: apiClient.updateProfile,
  deleteProfile: apiClient.deleteProfile,
}
const saved = new Map()

const definitions = [
  { name: 'pretrained_model_name_or_path', type: 'string', group: 'model' },
  { name: 'learning_rate', type: 'number', group: 'optimizer', effectiveDefault: 0.0001 },
  { name: 'network_dim', type: 'integer', group: 'network', default: 16, effectiveDefault: 32 },
  { name: 'wandb_api_key', type: 'string', group: 'logging', sensitive: true },
]

beforeEach(() => {
  setActivePinia(createPinia())
  saved.clear()
  globalThis.localStorage = {
    getItem: (key) => saved.get(key) ?? null,
    setItem: (key, value) => saved.set(key, value),
  }
  Object.assign(apiClient, originalMethods)
})

after(async () => {
  Object.assign(apiClient, originalMethods)
  await server.close()
  globalThis.localStorage = originalStorage
})

test('buildProfileDraft stores overrides without sensitive params and applyDraft restores them', () => {
  const draft = useDraftStore()
  draft.resetForTrainer(definitions, 'sdxl.lora', 'hash-1', false)
  draft.name = 'char_lora_v1'
  draft.dataset.root = 'train/char'
  draft.dataset.batchSize = 2
  draft.runtime.gpuIds = ['0']
  draft.setValue(definitions[0], 'models/sdxl.safetensors')
  draft.setValue(definitions[1], null)
  draft.setValue(definitions[2], 64)
  draft.setValue(definitions[3], 'secret-wandb-key')

  const snapshot = draft.buildProfileDraft('sdxl.lora', definitions)
  assert.equal(snapshot.trainerId, 'sdxl.lora')
  assert.equal(snapshot.name, 'char_lora_v1')
  assert.equal(snapshot.modelAssets.pretrained_model_name_or_path, 'models/sdxl.safetensors')
  assert.equal(snapshot.params.learning_rate, null)
  assert.equal(snapshot.params.network_dim, 64)
  assert.equal('wandb_api_key' in snapshot.params, false)

  const target = useDraftStore()
  target.resetForTrainer(definitions, 'sdxl.lora', 'hash-2', false)
  target.applyDraft(definitions, snapshot, 'hash-2')

  assert.equal(target.name, 'char_lora_v1')
  assert.equal(target.dataset.root, 'train/char')
  assert.equal(target.dataset.batchSize, 2)
  assert.deepEqual(target.runtime.gpuIds, ['0'])
  assert.equal(target.getValue(definitions[0]), 'models/sdxl.safetensors')
  assert.equal(target.getValue(definitions[1]), null)
  assert.equal(target.getValue(definitions[2]), 64)
  assert.equal(target.getValue(definitions[3]), undefined)
})

test('profiles store manages save, update, filter, and delete lifecycle', async () => {
  const store = useProfilesStore()
  const baseDraft = {
    trainerId: 'sdxl.lora',
    name: 'char_v1',
    modelAssets: {},
    dataset: { mode: 'simple', root: 'train/char' },
    params: { network_dim: 64 },
    runtime: { gpuIds: [], numCpuThreadsPerProcess: 8 },
    sample: { enabled: false, prompts: [] },
  }

  apiClient.listProfiles = async () => ({
    profiles: [
      {
        id: 'flux-style-1111',
        name: 'Flux Style',
        description: '',
        trainerId: 'flux.lora',
        outputName: 'flux_out',
        createdAt: '2026-01-01T00:00:00Z',
        updatedAt: '2026-01-01T00:00:00Z',
      },
    ],
  })
  apiClient.createProfile = async (payload) => ({
    version: 1,
    id: 'sdxl-char-2222',
    name: payload.name,
    description: payload.description || '',
    trainerId: payload.draft.trainerId,
    outputName: payload.draft.name || '',
    createdAt: '2026-01-02T00:00:00Z',
    updatedAt: '2026-01-02T00:00:00Z',
    draft: payload.draft,
  })
  apiClient.updateProfile = async (id, payload) => ({
    version: 1,
    id,
    name: payload.name || 'SDXL Char v2',
    description: payload.description || '',
    trainerId: 'sdxl.lora',
    outputName: 'char_v2',
    createdAt: '2026-01-02T00:00:00Z',
    updatedAt: '2026-01-03T00:00:00Z',
    draft: payload.draft || baseDraft,
  })
  apiClient.deleteProfile = async (id) => ({ deleted: true, id })

  await store.loadProfiles()
  assert.equal(store.profiles.length, 1)

  const created = await store.saveProfile({ name: 'SDXL Char', draft: baseDraft })
  assert.equal(created?.id, 'sdxl-char-2222')
  assert.equal(store.activeProfileId, 'sdxl-char-2222')
  assert.equal(store.forTrainer('sdxl.lora').length, 1)
  assert.equal(store.forTrainer('flux.lora').length, 1)

  const updated = await store.updateProfile('sdxl-char-2222', { name: 'SDXL Char v2' })
  assert.equal(updated?.name, 'SDXL Char v2')
  assert.equal(store.profiles[0].id, 'sdxl-char-2222')

  const deleted = await store.deleteProfile('sdxl-char-2222')
  assert.equal(deleted, true)
  assert.equal(store.activeProfileId, '')
  assert.equal(store.profiles.length, 1)
})
