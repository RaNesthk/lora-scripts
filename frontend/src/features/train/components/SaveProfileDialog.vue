<script setup lang="ts">
import { computed, ref, watch } from 'vue'

import type { TrainingProfileSummary } from '@/api/types'

const props = defineProps<{
  modelValue: boolean
  trainerId: string
  trainerTitle: string
  defaultName: string
  existingProfiles: TrainingProfileSummary[]
  activeProfileId: string
  saving: boolean
}>()

const emit = defineEmits<{
  'update:modelValue': [value: boolean]
  submit: [payload: { mode: 'create' | 'overwrite'; targetId?: string; name: string; description: string }]
}>()

const mode = ref<'create' | 'overwrite'>('create')
const targetId = ref('')
const name = ref('')
const description = ref('')

const canOverwrite = computed(() => props.existingProfiles.length > 0)
const selectedExisting = computed(() =>
  props.existingProfiles.find((item) => item.id === targetId.value),
)
const trimmedName = computed(() => name.value.trim())
const canSubmit = computed(() => {
  if (!trimmedName.value || !props.trainerId || props.saving) return false
  if (mode.value === 'overwrite' && !targetId.value) return false
  return true
})

watch(
  () => props.modelValue,
  (open) => {
    if (!open) return
    const active = props.existingProfiles.find((item) => item.id === props.activeProfileId)
    if (active) {
      mode.value = 'overwrite'
      targetId.value = active.id
      name.value = active.name
      description.value = active.description || ''
    } else {
      mode.value = 'create'
      targetId.value = props.existingProfiles[0]?.id || ''
      name.value = props.defaultName.trim() || ''
      description.value = ''
    }
  },
)

watch(mode, (nextMode) => {
  if (nextMode === 'overwrite') {
    if (!targetId.value && props.existingProfiles.length) {
      targetId.value = props.existingProfiles[0].id
    }
    if (selectedExisting.value) {
      name.value = selectedExisting.value.name
      description.value = selectedExisting.value.description || ''
    }
  } else if (!name.value.trim()) {
    name.value = props.defaultName.trim()
  }
})

watch(targetId, (id) => {
  if (mode.value !== 'overwrite') return
  const matched = props.existingProfiles.find((item) => item.id === id)
  if (matched) {
    name.value = matched.name
    description.value = matched.description || ''
  }
})

function handleClose() {
  emit('update:modelValue', false)
}

function handleSubmit() {
  if (!canSubmit.value) return
  emit('submit', {
    mode: mode.value,
    targetId: mode.value === 'overwrite' ? targetId.value : undefined,
    name: trimmedName.value,
    description: description.value.trim(),
  })
}
</script>

<template>
  <el-dialog
    :model-value="modelValue"
    title="保存训练预设"
    width="min(480px, 94vw)"
    append-to-body
    :close-on-click-modal="!saving"
    @update:model-value="emit('update:modelValue', $event)"
  >
    <form class="save-profile-form" @submit.prevent="handleSubmit">
      <div class="trainer-summary">
        <span>当前训练器</span>
        <strong>{{ trainerTitle || trainerId }}</strong>
      </div>

      <div v-if="canOverwrite" class="form-field">
        <span class="field-label">保存方式</span>
        <el-radio-group v-model="mode" size="small">
          <el-radio-button value="create">新建预设</el-radio-button>
          <el-radio-button value="overwrite">覆盖已有预设</el-radio-button>
        </el-radio-group>
      </div>

      <div v-if="mode === 'overwrite' && canOverwrite" class="form-field">
        <label class="field-label" for="overwrite-profile-select">选择要覆盖的预设</label>
        <el-select
          id="overwrite-profile-select"
          v-model="targetId"
          placeholder="选择已有预设"
          style="width: 100%"
        >
          <el-option
            v-for="item in existingProfiles"
            :key="item.id"
            :label="item.name"
            :value="item.id"
          />
        </el-select>
      </div>

      <div class="form-field">
        <label class="field-label" for="profile-name-input">
          预设名称 <em>必填</em>
        </label>
        <el-input
          id="profile-name-input"
          v-model="name"
          maxlength="100"
          show-word-limit
          placeholder="例如 SDXL 角色精调 1024"
          autocomplete="off"
        />
      </div>

      <div class="form-field">
        <label class="field-label" for="profile-description-input">备注说明</label>
        <el-input
          id="profile-description-input"
          v-model="description"
          type="textarea"
          :rows="3"
          maxlength="500"
          show-word-limit
          placeholder="记录适用数据规模、学习率策略或显存需求（可选）"
        />
      </div>

      <p class="save-hint">
        将保存当前训练器的模型资产、数据集配置、参数覆盖、运行设置与采样预览，不包含敏感凭据。
      </p>
    </form>

    <template #footer>
      <div class="dialog-footer">
        <el-button :disabled="saving" @click="handleClose">取消</el-button>
        <el-button type="primary" :loading="saving" :disabled="!canSubmit" @click="handleSubmit">
          {{ mode === 'overwrite' ? '覆盖保存' : '保存预设' }}
        </el-button>
      </div>
    </template>
  </el-dialog>
</template>

<style scoped>
.save-profile-form {
  display: grid;
  gap: 16px;
}

.trainer-summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md, 8px);
  background: var(--surface-sunken);
  font-size: 12px;
}

.trainer-summary span {
  color: var(--text-muted);
}

.trainer-summary strong {
  color: var(--text-strong);
  font-weight: 600;
}

.form-field {
  display: grid;
  gap: 6px;
}

.field-label {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--text-strong);
  font-size: 12px;
  font-weight: 600;
}

.field-label em {
  color: var(--danger);
  font-size: 10px;
  font-style: normal;
  font-weight: 600;
}

.save-hint {
  margin: 0;
  color: var(--text-muted);
  font-size: 12px;
  line-height: 1.5;
}

.dialog-footer {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}
</style>
