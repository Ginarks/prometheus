//! Multi-bank (`up` + `down`) GPU MXFP4 expert slab and CPU-RAM LRU cache for `nemochonk`.

use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;

use anyhow::Result;
use rayon::prelude::*;

use crate::qwen4_moe::config::{TensorSliceDesc, pread_exact};
use crate::wgsl_compute::InferGpuEngine;

use super::*;

pub(super) struct MappedShard {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(unix)]
    len: usize,
    file: File,
}

#[cfg(unix)]
unsafe impl Send for MappedShard {}
#[cfg(unix)]
unsafe impl Sync for MappedShard {}

#[cfg(unix)]
impl Drop for MappedShard {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

impl MappedShard {
    pub(super) fn open(file: File) -> Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let len = file.metadata()?.len() as usize;
            if len > 0 {
                let p = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
                        libc::PROT_READ,
                        libc::MAP_SHARED,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if p != libc::MAP_FAILED {
                    return Ok(Self { ptr: p as *const u8, len, file });
                }
            }
            Ok(Self { ptr: std::ptr::null(), len: 0, file })
        }
        #[cfg(not(unix))]
        {
            Ok(Self { file })
        }
    }

    pub(super) fn mapped_slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        #[cfg(unix)]
        {
            let start = offset as usize;
            let end = start.checked_add(len)?;
            if !self.ptr.is_null() && end <= self.len {
                return Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), len) });
            }
        }
        let _ = (offset, len);
        None
    }

    pub(super) fn prefetch_range(&self, offset: u64, len: usize) {
        #[cfg(unix)]
        {
            let start = offset as usize;
            let Some(end) = start.checked_add(len) else { return; };
            if !self.ptr.is_null() && end <= self.len && len > 0 {
                let page_off = start & !4095usize;
                let adj_len = end.saturating_sub(page_off);
                if adj_len > 0 {
                    unsafe {
                        let _ = libc::madvise(
                            self.ptr.add(page_off) as *mut libc::c_void,
                            adj_len,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (offset, len);
    }

    pub(super) fn read_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if let Some(src) = self.mapped_slice(offset, dst.len()) {
            dst.copy_from_slice(src);
            return Ok(());
        }
        pread_exact(&self.file, offset, dst)
    }
}

#[derive(Clone, Copy)]
pub(super) struct NemoSlotLoc {
    pub(super) slot_idx: usize,
}

pub(super) type NemoResolvedExperts = (HashMap<usize, NemoSlotLoc>, Vec<(usize, Arc<NemoRawExpert>)>);

pub(super) struct NemoRawExpert {
    pub(super) up: Vec<u8>,
    pub(super) down: Vec<u8>,
}

pub(super) struct NemoExpertSlab {
    pub(super) slots_per_bank: usize,
    pub(super) max_slots: usize,
    pub(super) u_stride: u64,
    pub(super) d_stride: u64,
    pub(super) u_banks: Vec<wgpu::Buffer>,
    pub(super) d_banks: Vec<wgpu::Buffer>,
    pub(super) slot_lut_buf: wgpu::Buffer,
    pub(super) bg_up_banks: wgpu::BindGroup,
    pub(super) bg_down_banks: wgpu::BindGroup,
    pub(super) bg_gemm_up_banks: wgpu::BindGroup,
    pub(super) bg_gemm_down_banks: wgpu::BindGroup,
    pub(super) scratch_pool: std::sync::Mutex<Vec<NemoRawExpert>>,
}

impl NemoExpertSlab {
    pub(super) fn new(
        eng: &InferGpuEngine,
        max_slots: usize,
        u_raw_max: u64,
        d_raw_max: u64,
        n_layers: usize,
        n_experts: usize,
    ) -> Result<Option<Self>> {
        if max_slots == 0 || u_raw_max == 0 || d_raw_max == 0 {
            return Ok(None);
        }
        let u_stride = u_raw_max.next_multiple_of(256);
        let d_stride = d_raw_max.next_multiple_of(256);
        let max_bind = (eng.max_storage_buffer_binding_size() as u64).min(eng.max_buffer_size());
        let per_slot_max = u_stride.max(d_stride);
        let slots_per_bank = (max_bind / per_slot_max).max(1) as usize;
        let max_banks = eng.nemo_max_slab_banks();
        let capped_slots = max_slots.min(max_banks * slots_per_bank);
        if capped_slots == 0 {
            return Ok(None);
        }
        let n_banks = capped_slots.div_ceil(slots_per_bank);
        let mut u_banks = Vec::with_capacity(n_banks);
        let mut d_banks = Vec::with_capacity(n_banks);
        for b in 0..n_banks {
            let count = if b + 1 == n_banks {
                capped_slots - b * slots_per_bank
            } else {
                slots_per_bank
            } as u64;
            u_banks.push(eng.new_storage_buffer("nemo_slab_u", count * u_stride + 16));
            d_banks.push(eng.new_storage_buffer("nemo_slab_d", count * d_stride + 16));
        }
        let bg_up_banks = eng.bind_nemo_moe_mxfp4_banks(true, &u_banks)?;
        let bg_down_banks = eng.bind_nemo_moe_mxfp4_banks(false, &d_banks)?;
        let bg_gemm_up_banks = eng.bind_nemo_moe_mxfp4_gemm_banks(true, &u_banks)?;
        let bg_gemm_down_banks = eng.bind_nemo_moe_mxfp4_gemm_banks(false, &d_banks)?;
        let lut_bytes = n_layers * n_experts * 16;
        let slot_lut_buf = eng.create_rw_buffer("nemo_slot_lut", lut_bytes as u64);
        eng.write_buffer_region(&slot_lut_buf, 0, &vec![0u8; lut_bytes]);
        let scratch_pool = (0..16)
            .map(|_| NemoRawExpert {
                up: vec![0u8; u_raw_max as usize],
                down: vec![0u8; d_raw_max as usize],
            })
            .collect();
        Ok(Some(Self {
            slots_per_bank,
            max_slots: capped_slots,
            u_stride,
            d_stride,
            u_banks,
            d_banks,
            slot_lut_buf,
            bg_up_banks,
            bg_down_banks,
            bg_gemm_up_banks,
            bg_gemm_down_banks,
            scratch_pool: std::sync::Mutex::new(scratch_pool),
        }))
    }

    #[inline]
    pub(super) fn loc(&self, slot_idx: usize, stride: u64) -> (usize, u64) {
        (
            slot_idx / self.slots_per_bank,
            ((slot_idx % self.slots_per_bank) as u64) * stride,
        )
    }

    pub(super) fn write_slot_slices(&self, eng: &InferGpuEngine, slot_idx: usize, up: &[u8], down: &[u8]) {
        let (bi, uo) = self.loc(slot_idx, self.u_stride);
        let (_, doff) = self.loc(slot_idx, self.d_stride);
        eng.write_buffer_region(&self.u_banks[bi], uo, up);
        eng.write_buffer_region(&self.d_banks[bi], doff, down);
    }

    pub(super) fn set_lut_entry(&self, eng: &InferGpuEngine, n_experts: usize, il: usize, eid: usize, slot_idx: usize) {
        let (bi, uo) = self.loc(slot_idx, self.u_stride);
        let (_, doff) = self.loc(slot_idx, self.d_stride);
        let entry = [bi as u32, (uo / 4) as u32, (doff / 4) as u32, 1u32];
        let off = ((il * n_experts + eid) * 16) as u64;
        eng.queue_write(&self.slot_lut_buf, off, bytemuck::bytes_of(&entry));
    }

    pub(super) fn clear_lut_entry(&self, eng: &InferGpuEngine, n_experts: usize, il: usize, eid: usize) {
        let off = ((il * n_experts + eid) * 16) as u64;
        eng.queue_write(&self.slot_lut_buf, off, bytemuck::bytes_of(&[0u32; 4]));
    }
}

pub(super) struct NemoExpertLru {
    pub(super) max_ram: usize,
    pub(super) tick: u64,
    pub(super) vram_map: HashMap<(usize, usize), (u64, NemoSlotLoc)>,
    pub(super) free_slots: Vec<usize>,
    pub(super) ram_map: HashMap<(usize, usize), (u64, Arc<NemoRawExpert>)>,
}

impl NemoExpertLru {
    pub(super) fn new(max_vram_entries: usize, max_ram_entries: usize) -> Self {
        Self {
            max_ram: max_ram_entries,
            tick: 0,
            vram_map: HashMap::with_capacity(max_vram_entries),
            free_slots: (0..max_vram_entries).rev().collect(),
            ram_map: HashMap::with_capacity(max_ram_entries),
        }
    }

    pub(super) fn get_vram(&mut self, key: (usize, usize)) -> Option<NemoSlotLoc> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_t, slot)) = self.vram_map.get_mut(&key) {
            *last_t = t;
            Some(*slot)
        } else {
            None
        }
    }

    pub(super) fn get_ram(&mut self, key: (usize, usize)) -> Option<Arc<NemoRawExpert>> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_t, arc)) = self.ram_map.get_mut(&key) {
            *last_t = t;
            Some(arc.clone())
        } else {
            None
        }
    }

    pub(super) fn insert_ram(&mut self, key: (usize, usize), raw: Arc<NemoRawExpert>) {
        if self.max_ram == 0 {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some(e) = self.ram_map.get_mut(&key) {
            *e = (t, raw);
            return;
        }
        while self.ram_map.len() >= self.max_ram {
            if let Some(oldest) = self
                .ram_map
                .iter()
                .min_by_key(|(_, (ut, _))| *ut)
                .map(|(k, _)| *k)
            {
                self.ram_map.remove(&oldest);
            } else {
                break;
            }
        }
        self.ram_map.insert(key, (t, raw));
    }

    pub(super) fn alloc_slot_avoiding(&mut self, il: usize, keep: &[usize]) -> Option<(usize, Option<(usize, usize)>)> {
        if let Some(s) = self.free_slots.pop() {
            return Some((s, None));
        }
        let oldest = self
            .vram_map
            .iter()
            .filter(|&(&(k_il, k_exp), _)| k_il != il || !keep.contains(&k_exp))
            .min_by_key(|(_, (ut, _))| *ut)
            .map(|(k, _)| *k)?;
        let (_, old_slot) = self.vram_map.remove(&oldest)?;
        Some((old_slot.slot_idx, Some(oldest)))
    }

    pub(super) fn insert_vram(&mut self, key: (usize, usize), val: NemoSlotLoc) {
        self.tick = self.tick.wrapping_add(1);
        self.vram_map.insert(key, (self.tick, val));
    }
}

impl NemochonkModel {
    pub(super) fn fetch_experts_raw(
        &self,
        il: usize,
        up_desc: &TensorSliceDesc,
        down_desc: &TensorSliceDesc,
        exp_ids: &[usize],
    ) -> Result<Vec<(usize, Arc<NemoRawExpert>)>> {
        let mut out: Vec<Option<Arc<NemoRawExpert>>> = vec![None; exp_ids.len()];
        let mut missing = Vec::new();
        {
            let mut cache = self.experts_cache.lock().unwrap();
            for (idx, &eid) in exp_ids.iter().enumerate() {
                if let Some(raw) = cache.get_ram((il, eid)) {
                    out[idx] = Some(raw);
                } else {
                    missing.push((idx, eid));
                }
            }
        }
        if !missing.is_empty() {
            let fetched: Vec<(usize, usize, Arc<NemoRawExpert>)> = missing
                .into_par_iter()
                .map(|(pos, exp_idx)| {
                    let read_sl = |desc: &TensorSliceDesc| -> Result<Vec<u8>> {
                        let mut buf = vec![0u8; desc.slice_bytes as usize];
                        self.shards[desc.shard_idx].read_into(
                            desc.file_offset + (exp_idx as u64) * desc.slice_bytes,
                            &mut buf,
                        )?;
                        Ok(buf)
                    };
                    let raw = Arc::new(NemoRawExpert {
                        up: read_sl(up_desc)?,
                        down: read_sl(down_desc)?,
                    });
                    Ok((pos, exp_idx, raw))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut cache = self.experts_cache.lock().unwrap();
            for (pos, eid, raw) in fetched {
                cache.insert_ram((il, eid), raw.clone());
                out[pos] = Some(raw);
            }
        }
        Ok(exp_ids
            .iter()
            .zip(out)
            .map(|(&eid, r)| (eid, r.unwrap()))
            .collect())
    }

    /// Resolve a layer's unique routed experts onto GPU slab slots, promoting any misses in one batch.
    pub(super) fn resolve_experts_to_slab(
        &self,
        il: usize,
        up_desc: &TensorSliceDesc,
        down_desc: &TensorSliceDesc,
        unique_ids: &[usize],
    ) -> Result<NemoResolvedExperts> {
        let mut by_id: HashMap<usize, NemoSlotLoc> = HashMap::new();
        let mut missing_ids = Vec::new();
        if self.slab.is_some() {
            let mut cache = self.experts_cache.lock().unwrap();
            for &eid in unique_ids {
                if let Some(loc) = cache.get_vram((il, eid)) {
                    by_id.insert(eid, loc);
                } else {
                    missing_ids.push(eid);
                }
            }
        } else {
            missing_ids = unique_ids.to_vec();
        }
        if missing_ids.is_empty() {
            return Ok((by_id, Vec::new()));
        }

        // Fast zero-copy path when shards are mmap-backed; fallback to scratch pool otherwise.
        if let (Some(eng), Some(slab)) = (self.gpu.as_ref(), self.slab.as_ref()) {
            let n_miss = missing_ids.len();
            let all_mapped = self.shards[up_desc.shard_idx]
                .mapped_slice(up_desc.file_offset, up_desc.slice_bytes as usize)
                .is_some()
                && self.shards[down_desc.shard_idx]
                    .mapped_slice(down_desc.file_offset, down_desc.slice_bytes as usize)
                    .is_some();
            if all_mapped {
                if missing_ids.len() >= 4 {
                    for &eid in &missing_ids {
                        self.shards[up_desc.shard_idx].prefetch_range(
                            up_desc.file_offset + (eid as u64) * up_desc.slice_bytes,
                            up_desc.slice_bytes as usize,
                        );
                        self.shards[down_desc.shard_idx].prefetch_range(
                            down_desc.file_offset + (eid as u64) * down_desc.slice_bytes,
                            down_desc.slice_bytes as usize,
                        );
                    }
                }
                let mut cache = self.experts_cache.lock().unwrap();
                for &eid in &missing_ids {
                    if let Some((slot_idx, evicted)) = cache.alloc_slot_avoiding(il, unique_ids) {
                        if let Some((old_il, old_eid)) = evicted {
                            slab.clear_lut_entry(eng, self.cfg.n_experts, old_il, old_eid);
                        }
                        let up_sl = self.shards[up_desc.shard_idx]
                            .mapped_slice(up_desc.file_offset + (eid as u64) * up_desc.slice_bytes, up_desc.slice_bytes as usize)
                            .unwrap();
                        let dn_sl = self.shards[down_desc.shard_idx]
                            .mapped_slice(down_desc.file_offset + (eid as u64) * down_desc.slice_bytes, down_desc.slice_bytes as usize)
                            .unwrap();
                        slab.write_slot_slices(eng, slot_idx, up_sl, dn_sl);
                        slab.set_lut_entry(eng, self.cfg.n_experts, il, eid, slot_idx);
                        let loc = NemoSlotLoc { slot_idx };
                        cache.insert_vram((il, eid), loc);
                        by_id.insert(eid, loc);
                    }
                }
                return Ok((by_id, Vec::new()));
            }
            let mut pool_bufs = {
                let mut pool = slab.scratch_pool.lock().unwrap();
                let take = n_miss.min(pool.len());
                pool.drain(..take).collect::<Vec<_>>()
            };
            while pool_bufs.len() < n_miss {
                pool_bufs.push(NemoRawExpert {
                    up: vec![0u8; up_desc.slice_bytes as usize],
                    down: vec![0u8; down_desc.slice_bytes as usize],
                });
            }
            pool_bufs
                .par_iter_mut()
                .zip(missing_ids.par_iter())
                .try_for_each(|(raw, &exp_idx)| -> Result<()> {
                    raw.up.resize(up_desc.slice_bytes as usize, 0);
                    raw.down.resize(down_desc.slice_bytes as usize, 0);
                    self.shards[up_desc.shard_idx].read_into(
                        up_desc.file_offset + (exp_idx as u64) * up_desc.slice_bytes,
                        &mut raw.up,
                    )?;
                    self.shards[down_desc.shard_idx].read_into(
                        down_desc.file_offset + (exp_idx as u64) * down_desc.slice_bytes,
                        &mut raw.down,
                    )?;
                    Ok(())
                })?;

            let mut cpu_fallback = Vec::new();
            {
                let mut cache = self.experts_cache.lock().unwrap();
                for (&eid, raw) in missing_ids.iter().zip(pool_bufs.iter()) {
                    if let Some((slot_idx, evicted)) = cache.alloc_slot_avoiding(il, unique_ids) {
                        if let Some((old_il, old_eid)) = evicted {
                            slab.clear_lut_entry(eng, self.cfg.n_experts, old_il, old_eid);
                        }
                        slab.write_slot_slices(eng, slot_idx, &raw.up, &raw.down);
                        slab.set_lut_entry(eng, self.cfg.n_experts, il, eid, slot_idx);
                        let loc = NemoSlotLoc { slot_idx };
                        cache.insert_vram((il, eid), loc);
                        by_id.insert(eid, loc);
                    } else {
                        cpu_fallback.push((
                            eid,
                            Arc::new(NemoRawExpert {
                                up: raw.up.clone(),
                                down: raw.down.clone(),
                            }),
                        ));
                    }
                }
            }
            let mut pool = slab.scratch_pool.lock().unwrap();
            let keep = 64usize.saturating_sub(pool.len());
            pool.extend(pool_bufs.into_iter().take(keep));
            return Ok((by_id, cpu_fallback));
        }

        let fetched = self.fetch_experts_raw(il, up_desc, down_desc, &missing_ids)?;
        Ok((by_id, fetched))
    }
}
