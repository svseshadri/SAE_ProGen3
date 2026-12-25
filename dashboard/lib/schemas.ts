import { z } from "zod";

export const VerificationStatusSchema = z.enum([
  "statistically_and_llm_verified",
  "statistically_verified",
  "llm_verified_heldout",
  "provisional_unverified",
  "unannotated",
]);

export const Milestone4TierSchema = z.enum([
  "Tier1_prime_steering_candidate",
  "Tier2_secondary_or_circuit",
  "Tier3_observational",
]);

export const SpatialScopeSchema = z.enum([
  "local_1aa",
  "local_motif",
  "domain_span",
  "global_sequence",
  "dead",
]);

export const AtlasFeatureCompactSchema = z.object({
  id: z.number().int().min(0).max(32767),
  s1a: z.number().nullable(),
  s8: z.number().nullable(),
  bg: z.number().nullable(),
  tok_bg: z.number().nullable(),
  or_s1a: z.number().nullable(),
  or_s8: z.number().nullable(),
  scope: z.string(),
  aa: z.string().nullable(),
  triv: z.boolean(),
  off_ser: z.number().nullable(),
  iqr_ser: z.number().nullable(),
  off_his: z.number().nullable(),
  xcos: z.number().nullable(),
  univ: z.boolean(),
  clade: z.boolean(),
  concept: z.string().nullable(),
  scale: z.string().nullable(),
  f1: z.number().nullable(),
  f1_z0: z.number().nullable(),
  qfrac: z.number().nullable(),
  q: z.number().nullable(),
  m3b_f1: z.number().nullable(),
  m3b_ok: z.boolean().nullable(),
  repro3: z.boolean().nullable(),
  vstatus: z.string(),
  m4: z.string().nullable(),
  llm: z.string().nullable(),
  llm_r: z.number().nullable(),
  llm_auc: z.number().nullable(),
  llm_f1: z.number().nullable(),
  llm_src: z.string().nullable().optional(),
  qgrp: z.string().nullable(),
  has_ex: z.boolean(),
  srank: z.number().int().nullable(),
  cpanel: z.boolean().optional(),
  crole: z.string().nullable().optional(),
  rescued: z.boolean().optional(),
  s8_conf: z.boolean().optional(),
});

export type AtlasFeatureCompact = z.infer<typeof AtlasFeatureCompactSchema>;

export const FeatureRichSchema = z.object({
  latent_id: z.number().int(),
  n_firing_seqs: z.number().int().nullable(),
  tok_fire_rate_s1a: z.number().nullable(),
  tok_fire_rate_s8: z.number().nullable(),
  tok_fire_rate_bg: z.number().nullable(),
  s1a_vs_bg_nat_cw_f1: z.number().nullable(),
  s8_vs_bg_nat_cw_f1: z.number().nullable(),
  median_active_tok_per_firing_seq: z.number().nullable(),
  peak_to_mean_ratio: z.number().nullable(),
  dominant_aa_cw_precision: z.number().nullable(),
  dominant_aa_cw_recall: z.number().nullable(),
  dominant_aa_cw_f1: z.number().nullable(),
  terminal_0_2_frac: z.number().nullable(),
  norm_pos_entropy: z.number().nullable(),
  s1a_iqr_offset_his57: z.number().nullable(),
  max_cos_s42: z.number().nullable(),
  partner_s42: z.number().int().nullable(),
  max_cos_s256: z.number().nullable(),
  partner_s256: z.number().int().nullable(),
  top_residue_concept: z.string().nullable(),
  top_residue_cw_f1: z.number().nullable(),
  top_residue_q_value: z.number().nullable(),
  top_clade_concept: z.string().nullable(),
  top_clade_cw_f1: z.number().nullable(),
  ms_n_supported_concepts: z.number().int().nullable(),
  ms_concept_entropy: z.number().nullable(),
  m3b_heldout_q_value: z.number().nullable(),
  biochemical_mechanism: z.string().nullable(),
  contrastive_distinction: z.string().nullable(),
  scope_prediction: z.string().nullable(),
  motif_or_rule: z.string().nullable(),
  confidence: z.string().nullable(),
  llm_val_n_windows: z.number().int().nullable(),
  llm_val_spearman_rho: z.number().nullable(),
  composite_steering_priority: z.number().nullable(),
});

export type FeatureRich = z.infer<typeof FeatureRichSchema>;

export const ResidueTokenSchema = z.object({
  pos: z.number().int(),
  aa: z.string(),
  act: z.number(),
});

export const ParsedWindowSchema = z.object({
  center_1idx: z.number().int().nullable(),
  seq_len: z.number().int().nullable(),
  start_1idx: z.number().int(),
  end_1idx: z.number().int(),
  residues: z.array(ResidueTokenSchema),
});

export const ExemplarItemSchema = z.object({
  accession: z.string(),
  role: z.string(),
  cluster_id: z.string().nullable(),
  peak_pos_1idx: z.number().int().nullable(),
  seq_len: z.number().int().nullable(),
  peak_aa: z.string().nullable(),
  peak_act: z.number().nullable(),
  n_active_tok: z.number().int().optional(),
  context: z.string(),
  window_plain: z.string(),
  window: ParsedWindowSchema,
});

export const LatentExemplarsSchema = z.object({
  latent_id: z.number().int(),
  discovery: z.object({
    positives: z.array(ExemplarItemSchema),
    negatives: z.array(ExemplarItemSchema),
  }),
  heldout_m3b: z.object({
    positives: z.array(ExemplarItemSchema),
    negatives: z.array(ExemplarItemSchema),
  }),
});

export type LatentExemplars = z.infer<typeof LatentExemplarsSchema>;

export const ProteinIndexRowSchema = z.object({
  accession: z.string(),
  entry_name: z.string().nullable(),
  organism: z.string().nullable(),
  role: z.string(),
  split: z.string(),
  reviewed: z.boolean().nullable(),
  seq_len: z.number().int(),
  ec_number: z.string().nullable(),
  domains: z.array(z.string()),
  n_active_latents: z.number().int(),
  top_latent_id: z.number().int().nullable(),
  top_latent_label: z.string().nullable(),
  max_activation: z.number().nullable(),
  has_sequence: z.boolean(),
});

export type ProteinIndexRow = z.infer<typeof ProteinIndexRowSchema>;

export const ProteinActivationHitSchema = z.object({
  latent_id: z.number().int(),
  label: z.string(),
  vstatus: z.string(),
  scope: z.string(),
  peak_pos_1idx: z.number().int().nullable(),
  peak_aa: z.string().nullable(),
  peak_act: z.number().nullable(),
  n_active_tok: z.number().int().optional(),
  window: ParsedWindowSchema,
});

export const ProteinDetailSchema = z.object({
  accession: z.string(),
  entry_name: z.string().nullable(),
  organism: z.string().nullable(),
  lineage: z.string().nullable(),
  role: z.string(),
  split: z.string(),
  reviewed: z.boolean().nullable(),
  seq_len: z.number().int(),
  ec_number: z.string().nullable(),
  sequence: z.string().nullable(),
  alphafold_pdb_url: z.string(),
  annotations: z.array(
    z.object({
      kind: z.string(),
      start: z.number().int(),
      end: z.number().int(),
      label: z.string(),
    })
  ),
  activations: z.array(ProteinActivationHitSchema),
});

export type ProteinDetail = z.infer<typeof ProteinDetailSchema>;

export const DataSourceManifestSchema = z.object({
  schema_version: z.string(),
  generated_utc: z.string(),
  reserved_cohort_opened: z.boolean(),
  n_sources: z.number().int(),
  sources: z.array(
    z.object({
      path: z.string(),
      format: z.string(),
      experiment: z.string(),
      checkpoint: z.string(),
      seed: z.string(),
      cohort: z.string(),
      transformation: z.string(),
      metric_definitions: z.string(),
      available: z.boolean(),
      size_bytes: z.number().int().nullable(),
      row_count: z.number().int().nullable().optional(),
      sha256: z.string().nullable(),
    })
  ),
});

export type DataSourceManifest = z.infer<typeof DataSourceManifestSchema>;

export type LatentCausalEvidence = {
  latent_id: number;
  in_curated_16_panel: boolean;
  panel_rank: number | null;
  panel_role: string | null;
  category: string | null;
  rescued_from_bg_filter: boolean;
  selection_note: string | null;
  excluded_s8_confounder: boolean;
  excluded_reason: string | null;
  matched_random_latent_id: number | null;
  orthogonal_control_seed: number | null;
  structural_3d: Array<{
    protein: string | null;
    pdb_id: string | null;
    pdb_residue: string | null;
    peak_aa: string | null;
    peak_z: number | null;
    is_active_on_protein: boolean | null;
    seq_offset_from_ser195: number | null;
    min_heavy_dist_ser195_og_A: number | null;
    min_heavy_dist_pos189_anchor_A: number | null;
    pos189_anchor_atom: string | null;
  }>;
  dms_top_sensitivities: Array<{
    protein: string;
    site_name: string;
    site_group: string;
    mean_abs_dz: number | null;
    max_abs_dz: number | null;
    top_mutation: string | null;
    top_dz: number | null;
  }>;
  dms_n120_ctrl_mean_abs_dz: number | null;
  impulse_logit_lens_2s: Array<{
    protein: string | null;
    condition: string | null;
    wt_aa_at_t: string | null;
    t_plus_1_wt_aa: string | null;
    t_plus_1_wt_dlogit: number | null;
    t_plus_1_top3: string | null;
    kl_t_plus_1: number | null;
  }>;
  gate_f_teacher_forced_knockout: Record<string, unknown> | null;
  gate_f_teacher_forced_best_amp: Record<string, unknown> | null;
  gate_f_teacher_forced_localized_all: Array<Record<string, unknown>>;
  gate_f_ar_frontier: {
    target_key: string;
    verdict: string;
    summary: string;
    dose_sweep: Array<Record<string, unknown>>;
    prefix_ablation: Array<Record<string, unknown>>;
    offtarget_fluency: Array<Record<string, unknown>>;
  } | null;
  gate_f_ar_part2_summary: Array<Record<string, unknown>>;
};
