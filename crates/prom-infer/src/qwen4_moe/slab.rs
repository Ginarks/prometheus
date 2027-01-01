//! 3-bank VRAM expert slab and CPU-RAM LRU expert cache.

use std::collections::HashMap;
use std::sync::Arc;


use crate::gguf_tensors::GgmlType;
use crate::wgsl_compute::{
    GpuMoeExpert, InferGpuEngine, ResidentSlab3,
};

#[derive(Clone, Copy)]
pub(super) struct CachedExpertSlot {
    pub(super) slot_idx: usize,
    pub(super) gate_ty: GgmlType,
    pub(super) gate_sz: u64,
    pub(super) up_ty: GgmlType,
    pub(super) up_sz: u64,
    pub(super) down_ty: GgmlType,
    pub(super) down_sz: u64,
}

pub(super) struct ExpertVramSlab {
    pub(super) slots_per_bank: usize,
    pub(super) g_stride: u64,
    pub(super) u_stride: u64,
    pub(super) d_stride: u64,
    pub(super) g_banks: Vec<wgpu::Buffer>,
    pub(super) u_banks: Vec<wgpu::Buffer>,
    pub(super) d_banks: Vec<wgpu::Buffer>,
    pub(super) dir_buf: Option<wgpu::Buffer>,
    pub(super) resident_dir_cap: usize,
}

impl ExpertVramSlab {
    pub(super) fn new_with_resident(
        eng: &InferGpuEngine,
        max_slots: usize,
        g_raw_max: u64,
        u_raw_max: u64,
        d_raw_max: u64,
        resident_slots: Option<usize>,
    ) -> Option<Self> {
        if max_slots == 0 || g_raw_max == 0 || u_raw_max == 0 || d_raw_max == 0 {
            return None;
        }
        let g_stride = g_raw_max.next_multiple_of(256);
        let u_stride = u_raw_max.next_multiple_of(256);
        let d_stride = d_raw_max.next_multiple_of(256);
        let max_bind = (eng.max_storage_buffer_binding_size() as u64).min(eng.max_buffer_size());
        let max_per_slot = g_stride.max(u_stride).max(d_stride);
        let max_slots_per_bank = (max_bind / max_per_slot).max(1) as usize;

        let (slots_per_bank, dir_buf, resident_dir_cap) = if let Some(tot) = resident_slots
            && tot <= 3 * max_slots_per_bank
        {
            let spb = tot.div_ceil(3).max(1);
            let dir_b = eng.new_storage_buffer("moe_dir_table", ((tot * 4) as u64).max(64));
            let init_ff = vec![0xFFu8; tot * 4];
            eng.write_buffer_region(&dir_b, 0, &init_ff);
            (spb, Some(dir_b), tot)
        } else {
            let cap_512 = ((512 * 1024 * 1024) / max_per_slot).max(1) as usize;
            (cap_512.min(max_slots_per_bank), None, 0)
        };
        let n_banks = max_slots.div_ceil(slots_per_bank);
        let mut g_banks = Vec::with_capacity(n_banks);
        let mut u_banks = Vec::with_capacity(n_banks);
        let mut d_banks = Vec::with_capacity(n_banks);
        for b in 0..n_banks {
            let count = if b + 1 == n_banks {
                max_slots - b * slots_per_bank
            } else {
                slots_per_bank
            } as u64;
            g_banks.push(eng.new_storage_buffer("moe_slab_g", count * g_stride));
            u_banks.push(eng.new_storage_buffer("moe_slab_u", count * u_stride));
            d_banks.push(eng.new_storage_buffer("moe_slab_d", count * d_stride));
        }
        Some(Self {
            slots_per_bank,
            g_stride,
            u_stride,
            d_stride,
            g_banks,
            u_banks,
            d_banks,
            dir_buf,
            resident_dir_cap,
        })
    }

    pub(super) fn as_resident3(&self) -> Option<ResidentSlab3<'_>> {
        let dir = self.dir_buf.as_ref()?;
        if self.g_banks.is_empty() || self.g_banks.len() > 3 {
            return None;
        }
        fn bank_ref(v: &[wgpu::Buffer], idx: usize) -> &wgpu::Buffer {
            v.get(idx).unwrap_or(&v[0])
        }
        Some(ResidentSlab3 {
            slots_per_bank: self.slots_per_bank,
            g_words: (self.g_stride / 4) as usize,
            u_words: (self.u_stride / 4) as usize,
            d_words: (self.d_stride / 4) as usize,
            g_banks: [&self.g_banks[0], bank_ref(&self.g_banks, 1), bank_ref(&self.g_banks, 2)],
            u_banks: [&self.u_banks[0], bank_ref(&self.u_banks, 1), bank_ref(&self.u_banks, 2)],
            d_banks: [&self.d_banks[0], bank_ref(&self.d_banks, 1), bank_ref(&self.d_banks, 2)],
            dir_buf: dir,
        })
    }

    #[inline]
    pub(super) fn loc(&self, slot_idx: usize, stride: u64) -> (usize, u64) {
        (slot_idx / self.slots_per_bank, ((slot_idx % self.slots_per_bank) as u64) * stride)
    }

    pub(super) fn write_slot_slices(&self, eng: &InferGpuEngine, slot_idx: usize, gate: &[u8], up: &[u8], down: &[u8]) {
        let (bi, go) = self.loc(slot_idx, self.g_stride);
        let (_, uo) = self.loc(slot_idx, self.u_stride);
        let (_, doff) = self.loc(slot_idx, self.d_stride);
        eng.write_buffer_region(&self.g_banks[bi], go, gate);
        eng.write_buffer_region(&self.u_banks[bi], uo, up);
        eng.write_buffer_region(&self.d_banks[bi], doff, down);
    }

    pub(super) fn write_slot(&self, eng: &InferGpuEngine, slot_idx: usize, raw: &RawExpertBytes) {
        self.write_slot_slices(eng, slot_idx, &raw.gate, &raw.up, &raw.down);
    }

    pub(super) fn gpu_expert(&self, weight: f32, slot: CachedExpertSlot) -> GpuMoeExpert<'_> {
        let (bi, go) = self.loc(slot.slot_idx, self.g_stride);
        let (_, uo) = self.loc(slot.slot_idx, self.u_stride);
        let (_, doff) = self.loc(slot.slot_idx, self.d_stride);
        GpuMoeExpert {
            weight,
            gate_buf: &self.g_banks[bi],
            gate_ty: slot.gate_ty,
            gate_off: go,
            gate_sz: std::num::NonZeroU64::new(slot.gate_sz.next_multiple_of(4)),
            up_buf: &self.u_banks[bi],
            up_ty: slot.up_ty,
            up_off: uo,
            up_sz: std::num::NonZeroU64::new(slot.up_sz.next_multiple_of(4)),
            down_buf: &self.d_banks[bi],
            down_ty: slot.down_ty,
            down_off: doff,
            down_sz: std::num::NonZeroU64::new(slot.down_sz.next_multiple_of(4)),
        }
    }
}

pub(super) struct RawExpertBytes {
    pub(super) gate: Vec<u8>,
    pub(super) up: Vec<u8>,
    pub(super) down: Vec<u8>,
}

pub(super) struct ExpertLruCache {
    pub(super) max_entries: usize,
    pub(super) max_ram: usize,
    pub(super) tick: u64,
    pub(super) vram_map: HashMap<(usize, usize), (u64, CachedExpertSlot)>,
    pub(super) free_slots: Vec<usize>,
    pub(super) ram_map: HashMap<(usize, usize), (u64, Arc<RawExpertBytes>)>,
}

impl ExpertLruCache {
    pub(super) fn new(max_vram_entries: usize, max_ram_entries: usize) -> Self {
        Self {
            max_entries: max_vram_entries,
            max_ram: max_ram_entries,
            tick: 0,
            vram_map: HashMap::with_capacity(max_vram_entries),
            free_slots: (0..max_vram_entries).rev().collect(),
            ram_map: HashMap::with_capacity(max_ram_entries),
        }
    }

    pub(super) fn get_vram(&mut self, key: (usize, usize)) -> Option<CachedExpertSlot> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_t, slot)) = self.vram_map.get_mut(&key) {
            *last_t = t;
            Some(*slot)
        } else {
            None
        }
    }

    pub(super) fn get_ram(&mut self, key: (usize, usize)) -> Option<Arc<RawExpertBytes>> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_t, arc)) = self.ram_map.get_mut(&key) {
            *last_t = t;
            Some(arc.clone())
        } else {
            None
        }
    }

    pub(super) fn insert_ram(&mut self, key: (usize, usize), raw: Arc<RawExpertBytes>) {
        if self.max_ram == 0 {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some(entry) = self.ram_map.get_mut(&key) {
            *entry = (t, raw);
            return;
        }
        while self.ram_map.len() >= self.max_ram {
            if let Some(oldest_key) = self
                .ram_map
                .iter()
                .min_by_key(|(_, (used_t, _))| *used_t)
                .map(|(k, _)| *k)
            {
                self.ram_map.remove(&oldest_key);
            } else {
                break;
            }
        }
        self.ram_map.insert(key, (t, raw));
    }

    pub(super) fn alloc_slot_avoiding(&mut self, il: usize, keep_exp_ids: &[usize]) -> Option<usize> {
        if let Some(s) = self.free_slots.pop() {
            return Some(s);
        }
        let oldest_key = self
            .vram_map
            .iter()
            .filter(|&(&(k_il, k_exp), _)| k_il != il || !keep_exp_ids.contains(&k_exp))
            .min_by_key(|(_, (used_t, _))| *used_t)
            .map(|(k, _)| *k)?;
        let (_, old_slot) = self.vram_map.remove(&oldest_key)?;
        Some(old_slot.slot_idx)
    }

    pub(super) fn insert_vram(&mut self, key: (usize, usize), val: CachedExpertSlot) {
        self.tick = self.tick.wrapping_add(1);
        self.vram_map.insert(key, (self.tick, val));
    }
}


pub(super) struct ResolvedVramExperts {
    pub(super) vram_by_id: HashMap<usize, CachedExpertSlot>,
    pub(super) missing_raw: Vec<(usize, Arc<RawExpertBytes>)>,
    pub(super) n_miss: usize,
    pub(super) to_promote: usize,
}

