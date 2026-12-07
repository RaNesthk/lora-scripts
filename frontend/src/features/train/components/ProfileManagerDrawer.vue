<script setup lang="ts">
import { computed, ref } from 'vue'
import { Delete, Download, FolderAdd, Refresh, Search, Upload } from '@element-plus/icons-vue'

import SegmentedControl from '@/components/SegmentedControl.vue'
import type { TrainerSummary, TrainingProfileSummary } from '@/api/types'

const props = defineProps<{
  modelValue: boolean
  profiles: TrainingProfileSummary[]
  trainers: TrainerSummary[]
  currentTrainerId: string
  activeProfileId: string
  loading: boolean
  saving: boolean
  error: string
}>()

const emit = defineEmits<{
  'update:modelValue': [value: boolean]
  load: [profile: TrainingProfileSummary]
  overwrite: [profile: TrainingProfileSummary]
  delete: [profile: TrainingProfileSummary]
  refresh: []
  create: []
}>()

const keyword = ref('')
const scope = ref<'current' | 'all'>('current')
const scopeOptions = [
  { label: '当前训练器', value: 'current' },
  { label: '全部训练器', value: 'all' },
] as const

const trainerTitleMap = computed(() => {
  const map: Record<string, string> = {}
  for (const trainer of props.trainers) {
    map[trainer.id] = trainer.title
  }
  return map
})

const filteredProfiles = computed(() => {
  const q = keyword.value.trim().toLowerCase()
  return props.profiles.filter((item) => {
    if (scope.value === 'current' && props.currentTrainerId && item.trainerId !== props.currentTrainerId) {
      return false
    }
    if (!q) return true
    return (
      item.name.toLowerCase().includes(q) ||
      item.description.toLowerCase().includes(q) ||
      item.trainerId.toLowerCase().includes(q) ||
      (trainerTitleMap.value[item.trainerId] || '').toLowerCase().includes(q) ||
      item.outputName.toLowerCase().includes(q)
    )
  })
})

function formatTimestamp(iso: string) {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function trainerLabel(trainerId: string) {
  return trainerTitleMap.value[trainerId] || trainerId
}
</script>

<template>
  <el-drawer
    :model-value="modelValue"
    title="训练预设"
    size="min(440px, 100vw)"
    append-to-body
    @update:model-value="emit('update:modelValue', $event)"
  >
    <div class="profile-drawer">
      <div class="drawer-toolbar">
        <el-input
          v-model="keyword"
          :prefix-icon="Search"
          clearable
          placeholder="搜索预设名称、备注或训练器"
        />
        <div class="toolbar-row">
          <SegmentedControl
            :model-value="scope"
            :options="scopeOptions"
            accessible-label="预设筛选范围"
            @update:model-value="(value) => (scope = value as 'current' | 'all')"
          />
          <div class="toolbar-actions">
            <el-button text :icon="Refresh" :loading="loading" @click="emit('refresh')">刷新</el-button>
            <el-button type="primary" plain size="small" :icon="FolderAdd" @click="emit('create')">
              保存当前
            </el-button>
          </div>
        </div>
      </div>

      <el-alert
        v-if="error"
        type="error"
        :title="error"
        show-icon
        :closable="false"
      />

      <div v-if="loading && !profiles.length" class="drawer-skeleton">
        <el-skeleton :rows="5" animated />
      </div>

      <div v-else-if="!filteredProfiles.length" class="drawer-empty">
        <el-empty
          :description="
            profiles.length
              ? '当前筛选条件下没有匹配的预设'
              : '还没有保存的训练预设'
          "
        >
          <el-button type="primary" :icon="FolderAdd" @click="emit('create')">
            保存当前训练配置
          </el-button>
        </el-empty>
      </div>

      <ul v-else class="profile-list">
        <li
          v-for="item in filteredProfiles"
          :key="item.id"
          class="profile-item"
          :class="{ active: item.id === activeProfileId }"
        >
          <div class="profile-head">
            <div class="profile-title">
              <strong>{{ item.name }}</strong>
              <el-tag v-if="item.id === activeProfileId" size="small" type="primary" effect="plain">
                当前使用
              </el-tag>
            </div>
            <span class="profile-time">{{ formatTimestamp(item.updatedAt) }}</span>
          </div>

          <div class="profile-meta">
            <span class="trainer-chip">{{ trainerLabel(item.trainerId) }}</span>
            <span v-if="item.outputName" class="output-name">输出：{{ item.outputName }}</span>
          </div>

          <p v-if="item.description" class="profile-desc">{{ item.description }}</p>

          <div class="profile-actions">
            <el-button
              type="primary"
              size="small"
              :icon="Download"
              @click="emit('load', item)"
            >
              加载
            </el-button>
            <el-button
              v-if="item.trainerId === currentTrainerId"
              size="small"
              :icon="Upload"
              :disabled="saving"
              @click="emit('overwrite', item)"
            >
              覆盖更新
            </el-button>
            <el-button
              size="small"
              text
              type="danger"
              :icon="Delete"
              @click="emit('delete', item)"
            >
              删除
            </el-button>
          </div>
        </li>
      </ul>
    </div>
  </el-drawer>
</template>

<style scoped>
.profile-drawer {
  display: grid;
  gap: 16px;
}

.drawer-toolbar {
  display: grid;
  gap: 10px;
}

.toolbar-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}

.toolbar-actions {
  display: flex;
  align-items: center;
  gap: 6px;
}

.drawer-skeleton,
.drawer-empty {
  padding: 20px 0;
}

.profile-list {
  margin: 0;
  padding: 0;
  list-style: none;
  display: grid;
  gap: 10px;
}

.profile-item {
  display: grid;
  gap: 8px;
  padding: 12px 14px;
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md, 8px);
  background: var(--surface);
  transition: border-color 140ms ease, background-color 140ms ease;
}

.profile-item:hover {
  border-color: var(--border);
  background: var(--surface-hover);
}

.profile-item.active {
  border-color: var(--brand-strong);
  background: color-mix(in srgb, var(--brand-soft) 45%, var(--surface));
}

.profile-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.profile-title {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  min-width: 0;
}

.profile-title strong {
  color: var(--text-strong);
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.profile-time {
  flex: 0 0 auto;
  color: var(--text-muted);
  font-size: 11px;
  font-family: var(--font-mono);
}

.profile-meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12px;
}

.trainer-chip {
  padding: 2px 7px;
  border-radius: 5px;
  background: var(--surface-sunken);
  color: var(--text-secondary);
  font-size: 11px;
  font-weight: 500;
}

.output-name {
  color: var(--text-muted);
  font-family: var(--font-mono);
  font-size: 11px;
}

.profile-desc {
  margin: 0;
  color: var(--text-secondary);
  font-size: 12px;
  line-height: 1.5;
  overflow-wrap: anywhere;
}

.profile-actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 2px;
}
</style>
