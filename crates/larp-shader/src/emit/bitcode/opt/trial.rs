#![allow(dead_code)]
use super::super::Block;
use super::gfx_flow::Flow;
use super::*;

const MOST_TRIALS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fit {
    Prefix,
    Skip,
}

struct Mark {
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    consts: usize,
    types: usize,
}

impl Module {
    fn mark(&self) -> Mark {
        Mark {
            blocks: self.blocks.clone(),
            insts: self.insts.clone(),
            consts: self.consts.len(),
            types: self.types.len(),
        }
    }

    fn return_to(&mut self, mark: &Mark) {
        self.blocks.clone_from(&mark.blocks);
        self.insts.clone_from(&mark.insts);
        for constant in self.consts.drain(mark.consts..) {
            self.const_ids.remove(&constant);
        }
        for def in self.types.drain(mark.types..) {
            self.type_ids.remove(&def);
        }
        for cached in [
            &mut self.ty_void,
            &mut self.ty_i1,
            &mut self.ty_i8,
            &mut self.ty_i32,
            &mut self.ty_f32,
        ] {
            *cached = cached.filter(|t| (t.0 as usize) < mark.types);
        }
    }

    /// These late rewrites may allocate instructions, constants and types
    /// but never declare functions or resources. Reject malformed SSA in
    /// release builds too. Keep the speculative copy off the default path.
    pub(crate) fn checked_rewrite(&mut self, apply: impl FnOnce(&mut Self) -> bool) -> bool {
        let mark = self.mark();
        if apply(self) && self.well_formed().is_ok() {
            return true;
        }
        self.return_to(&mark);
        false
    }

    pub(super) fn register_peak(&self) -> usize {
        Flow::new(self).map_or(0, |f| f.peak(self))
    }

    pub(super) fn apply_fitting(
        &mut self,
        offered: usize,
        fit: Fit,
        fits: impl Fn(usize) -> bool,
        apply: impl Fn(&mut Self, &[usize]),
    ) -> (Vec<usize>, Option<usize>) {
        let mark = self.mark();
        let (mut taken, mut peak) = (Vec::new(), None);
        let mut waiting = vec![0..offered];
        let mut refused = Vec::new();
        for _ in 0..MOST_TRIALS {
            let Some(next) = waiting.pop().filter(|next| !next.is_empty()) else {
                break;
            };
            let mut tried = taken.clone();
            tried.extend(next.clone());
            let after = (tried != refused).then(|| {
                apply(self, &tried);
                self.register_peak()
            });
            if let Some(after) = after.filter(|&after| fits(after)) {
                (taken, peak) = (tried, Some(after));
                if waiting.is_empty() {
                    return (taken, peak);
                }
            } else if next.len() > 1 {
                refused = tried;
                let half = next.start + next.len() / 2;
                waiting.push(half..next.end);
                waiting.push(next.start..half);
            } else if fit == Fit::Prefix {
                waiting.clear();
            }
            if after.is_some() {
                self.return_to(&mark);
            }
        }
        if !taken.is_empty() {
            apply(self, &taken);
        }
        (taken, peak)
    }
}
