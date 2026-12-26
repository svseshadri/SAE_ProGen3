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

export const Milestone5MetricSummarySchema = z.object({
  n: z.number().int(),
  median: z.number().nullable(),
  mean: z.number().nullable(),
  iqr: z.number().nullable(),
});

export const Milestone5ConditionSummarySchema = z.object({
  n_total: z.number().int(),
  gdsggp_rate: z.number(),
  ser195_retained_rate: z.number(),
  gly193_retained_rate: z.number(),
  global_plddt: Milestone5MetricSummarySchema,
  local_window_plddt: Milestone5MetricSummarySchema,
  ptm: Milestone5MetricSummarySchema,
  ranking_score: Milestone5MetricSummarySchema,
  scaffold_ca_rmsd_vs_wt: Milestone5MetricSummarySchema,
  local_window_ca_rmsd_vs_wt: Milestone5MetricSummarySchema,
  scaffold_aligned_local_rmsd_vs_wt: Milestone5MetricSummarySchema,
  oxyanion_n193_n195_dist_a: Milestone5MetricSummarySchema,
  oxyanion_n193_n195_abs_dev_from_wt_a: Milestone5MetricSummarySchema,
  his57_ne2_ser195_og_dist_a: Milestone5MetricSummarySchema,
  asp102_od_his57_nd1_dist_a: Milestone5MetricSummarySchema,
});

export const Milestone5StatComparisonSchema = z.object({
  metric: z.string(),
  cond_a: z.string(),
  cond_b: z.string(),
  n_a: z.number().int(),
  n_b: z.number().int(),
  median_a: z.number().nullable(),
  median_b: z.number().nullable(),
  mean_a: z.number().nullable(),
  mean_b: z.number().nullable(),
  n_pairs: z.number().int(),
  paired_mean_diff_a_minus_b: z.number().nullable(),
  paired_median_diff_a_minus_b: z.number().nullable(),
  mwu_u: z.number().nullable(),
  mwu_p: z.number().nullable(),
  paired_perm_p: z.number().nullable(),
  n_perm: z.number().int(),
});

export const Milestone5StructureRecordSchema = z.object({
  structure_id: z.string(),
  accession: z.string(),
  backbone_group: z.string(),
  condition: z.string(),
  condition_type: z.string(),
  dose_sigma: z.number().nullable(),
  seed_idx: z.number().int(),
  sample_seed: z.number().int(),
  full_len_aa: z.number().int(),
  has_gdsggp: z.boolean(),
  has_ps00135_core: z.boolean(),
  has_swg: z.boolean(),
  completion_35aa: z.string(),
  full_sequence_nll: z.number().nullable(),
  suffix_nll: z.number().nullable(),
  ranking_score: z.number().nullable(),
  ptm: z.number().nullable(),
  global_plddt: z.number().nullable(),
  local_window_plddt: z.number().nullable(),
  scaffold_ca_rmsd_vs_wt: z.number().nullable(),
  local_window_ca_rmsd_vs_wt: z.number().nullable(),
  scaffold_aligned_local_rmsd_vs_wt: z.number().nullable(),
  scaffold_ca_rmsd_vs_pdb: z.number().nullable(),
  local_window_ca_rmsd_vs_pdb: z.number().nullable(),
  oxyanion_n193_n195_dist_a: z.number().nullable(),
  oxyanion_n193_n195_abs_dev_from_wt_a: z.number().nullable(),
  res193_phi_deg: z.number().nullable(),
  res193_psi_deg: z.number().nullable(),
  his57_ne2_ser195_og_dist_a: z.number().nullable(),
  asp102_od_his57_nd1_dist_a: z.number().nullable(),
  res57_aa: z.string(),
  res102_aa: z.string(),
  res189_aa: z.string(),
  res193_aa: z.string(),
  res195_aa: z.string(),
  his57_1idx: z.number().int(),
  asp102_1idx: z.number().int(),
  s1_189_1idx: z.number().int(),
  gly193_1idx: z.number().int(),
  ser195_1idx: z.number().int(),
  window_start_1idx: z.number().int(),
  window_end_1idx: z.number().int(),
  window_start: z.number().int(),
  window_end: z.number().int(),
  window_sequence: z.string(),
  cif_rel_path: z.string(),
  cif_available: z.boolean(),
});

export type Milestone5StructureRecord = z.infer<typeof Milestone5StructureRecordSchema>;

export const Milestone5BackboneMetaSchema = z.object({
  accession: z.string(),
  label: z.string(),
  short_label: z.string(),
  backbone_group: z.string(),
  domain_note: z.string(),
  pdb_ref_id: z.string().nullable(),
  full_len_aa: z.number().int(),
});

export const Milestone5Gly193DataSchema = z.object({
  milestone: z.string(),
  target_latent: z.string(),
  target_latent_id: z.number().int(),
  af3_configuration: z.record(z.string(), z.unknown()),
  design: z.object({
    backbones: z.array(z.string()),
    conditions: z.array(z.string()),
    seeds_per_cell: z.number().int(),
    n_generated_sequences: z.number().int(),
    n_wt_references: z.number().int(),
    n_total_af3_structures: z.number().int(),
  }),
  experimental_pdb_references: z.record(z.string(), z.record(z.string(), z.unknown())),
  timing_summary: z.record(z.string(), z.unknown()),
  backbones: z.array(Milestone5BackboneMetaSchema),
  condition_summary: z.record(z.string(), Milestone5ConditionSummarySchema),
  statistical_comparisons: z.array(Milestone5StatComparisonSchema),
  structures: z.array(Milestone5StructureRecordSchema),
});

export type Milestone5Gly193Data = z.infer<typeof Milestone5Gly193DataSchema>;

export const Milestone5bConditionSummarySchema = z.object({
  n_total: z.number().int(),
  swg_rate: z.number(),
  trp215_rate: z.number(),
  cys220_retained_rate: z.number(),
  global_plddt: Milestone5MetricSummarySchema,
  local_window_plddt: Milestone5MetricSummarySchema,
  ptm: Milestone5MetricSummarySchema,
  ranking_score: Milestone5MetricSummarySchema,
  scaffold_ca_rmsd_vs_wt: Milestone5MetricSummarySchema,
  local_window_ca_rmsd_vs_wt: Milestone5MetricSummarySchema,
  scaffold_aligned_local_rmsd_vs_wt: Milestone5MetricSummarySchema,
  swg213_217_ca_rmsd_vs_wt: Milestone5MetricSummarySchema,
  ser214_ca_gly216_ca_dist_a: Milestone5MetricSummarySchema,
  cys191_sg_cys220_sg_dist_a: Milestone5MetricSummarySchema,
});

export const Milestone5bStructureRecordSchema = z.object({
  structure_id: z.string(),
  accession: z.string(),
  backbone_group: z.string(),
  condition: z.string(),
  condition_type: z.string(),
  dose_sigma: z.number().nullable(),
  seed_idx: z.number().int(),
  sample_seed: z.number().int(),
  full_len_aa: z.number().int(),
  has_swg: z.boolean(),
  has_trp215: z.boolean(),
  has_cys220: z.boolean(),
  completion_25aa: z.string(),
  full_sequence_nll: z.number().nullable(),
  suffix_nll: z.number().nullable(),
  ranking_score: z.number().nullable(),
  ptm: z.number().nullable(),
  global_plddt: z.number().nullable(),
  local_window_plddt: z.number().nullable(),
  scaffold_ca_rmsd_vs_wt: z.number().nullable(),
  local_window_ca_rmsd_vs_wt: z.number().nullable(),
  scaffold_aligned_local_rmsd_vs_wt: z.number().nullable(),
  swg213_217_ca_rmsd_vs_wt: z.number().nullable(),
  scaffold_ca_rmsd_vs_pdb: z.number().nullable(),
  local_window_ca_rmsd_vs_pdb: z.number().nullable(),
  ser214_ca_gly216_ca_dist_a: z.number().nullable(),
  trp215_phi_deg: z.number().nullable(),
  trp215_psi_deg: z.number().nullable(),
  cys191_sg_cys220_sg_dist_a: z.number().nullable(),
  res191_aa: z.string(),
  res213_aa: z.string(),
  res214_aa: z.string(),
  res215_aa: z.string(),
  res216_aa: z.string(),
  res220_aa: z.string(),
  cys191_1idx: z.number().int(),
  val213_1idx: z.number().int(),
  ser214_1idx: z.number().int(),
  trp215_1idx: z.number().int(),
  gly216_1idx: z.number().int(),
  cys220_1idx: z.number().int(),
  window_start_1idx: z.number().int(),
  window_end_1idx: z.number().int(),
  window_start: z.number().int(),
  window_end: z.number().int(),
  window_sequence: z.string(),
  cif_rel_path: z.string(),
  cif_available: z.boolean(),
});

export type Milestone5bStructureRecord = z.infer<typeof Milestone5bStructureRecordSchema>;

export const Milestone5bVal213DataSchema = z.object({
  milestone: z.string(),
  target_latent: z.string(),
  target_latent_id: z.number().int(),
  selected_pareto_alpha: z.number(),
  stage1_gate: z.record(z.string(), z.unknown()),
  stage1_frontier: z.array(z.record(z.string(), z.unknown())),
  design: z.object({
    backbones: z.array(z.string()),
    conditions: z.array(z.string()),
    n_generated_sequences: z.number().int(),
    n_wt_references: z.number().int(),
    n_total_af3_structures: z.number().int(),
  }),
  experimental_pdb_references: z.record(z.string(), z.record(z.string(), z.unknown())),
  backbones: z.array(Milestone5BackboneMetaSchema),
  condition_summary: z.record(z.string(), Milestone5bConditionSummarySchema),
  statistical_comparisons: z.array(Milestone5StatComparisonSchema),
  structures: z.array(Milestone5bStructureRecordSchema),
});

export type Milestone5bVal213Data = z.infer<typeof Milestone5bVal213DataSchema>;

export const Milestone5cPgvytkDataSchema = z.object({
  milestone: z.string(),
  target_latent_id: z.number().int(),
  target_latent: z.string(),
  observational_m3b_r: z.number(),
  scorecard: z.record(z.string(), z.unknown()),
  dose_sweep: z.array(z.record(z.string(), z.unknown())),
});
export type Milestone5cPgvytkData = z.infer<typeof Milestone5cPgvytkDataSchema>;

export const Milestone5dS1MultilatentDataSchema = z.object({
  milestone: z.string(),
  cluster_latent_ids: z.array(z.number().int()),
  scorecard: z.record(z.string(), z.unknown()),
  dose_schedule_sweep: z.array(z.record(z.string(), z.unknown())),
});
export type Milestone5dS1MultilatentData = z.infer<typeof Milestone5dS1MultilatentDataSchema>;

export const Phase2aL4SaeDataSchema = z.object({
  milestone: z.string(),
  hidden_index: z.number().int(),
  scorecard: z.record(z.string(), z.unknown()),
  training_metrics: z.array(z.record(z.string(), z.unknown())),
  top_candidates: z.array(z.record(z.string(), z.unknown())),
});
export type Phase2aL4SaeData = z.infer<typeof Phase2aL4SaeDataSchema>;

export const Phase2bStructureRecordSchema = z.object({
  structure_id: z.string(),
  accession: z.string(),
  condition: z.string(),
  seed_idx: z.number().int(),
  pair_slot: z.number().int(),
  wt_aa189: z.string(),
  completion_aa189: z.string(),
  aligned_res189_aa: z.string(),
  pos189_class: z.string(),
  is_d189_to_chym189_switch: z.boolean(),
  has_gdsggp: z.boolean(),
  has_swg: z.boolean(),
  res57_aa: z.string(),
  res102_aa: z.string(),
  res193_aa: z.string(),
  res195_aa: z.string(),
  aligned_res191_aa: z.string(),
  aligned_res216_aa: z.string(),
  aligned_res220_aa: z.string(),
  cys191_c220_intact: z.boolean(),
  ptm: z.number().nullable(),
  ranking_score: z.number().nullable(),
  global_plddt: z.number().nullable(),
  local_40aa_plddt: z.number().nullable(),
  scaffold_ca_rmsd_wt_a: z.number().nullable(),
  local_40aa_ca_rmsd_wt_a: z.number().nullable(),
  gdsggp_193_198_ca_rmsd_wt_a: z.number().nullable(),
  oxyanion_n193_n195_dist_a: z.number().nullable(),
  his57_ne2_ser195_og_dist_a: z.number().nullable(),
  asp102_od_his57_nd1_dist_a: z.number().nullable(),
  s1_width_189ca_216ca_a: z.number().nullable(),
  disulfide_c191_c220_sg_a: z.number().nullable(),
  his57_1idx: z.number().int(),
  asp102_1idx: z.number().int(),
  pos189_1idx: z.number().int(),
  cys191_1idx: z.number().int(),
  gly193_1idx: z.number().int(),
  ser195_1idx: z.number().int(),
  gly216_1idx: z.number().int(),
  cys220_1idx: z.number().int(),
  window_start_1idx: z.number().int(),
  window_end_1idx: z.number().int(),
  window_start: z.number().int(),
  window_end: z.number().int(),
  window_sequence: z.string(),
  completion_40aa: z.string(),
  cif_rel_path: z.string(),
  cif_available: z.boolean(),
});
export type Phase2bStructureRecord = z.infer<typeof Phase2bStructureRecordSchema>;

export const Phase2bBackboneMetaSchema = z.object({
  accession: z.string(),
  label: z.string(),
  short_label: z.string(),
  wt_aa189: z.string(),
  domain_note: z.string(),
});

export const Phase2bL4L6DataSchema = z.object({
  milestone: z.string(),
  circuit_scorecard: z.record(z.string(), z.unknown()),
  attribution: z.array(z.record(z.string(), z.unknown())),
  synergy_sweep: z.array(z.record(z.string(), z.unknown())),
  af3_scorecard: z.record(z.string(), z.unknown()),
  backbones: z.array(Phase2bBackboneMetaSchema),
  structures: z.array(Phase2bStructureRecordSchema),
});
export type Phase2bL4L6Data = z.infer<typeof Phase2bL4L6DataSchema>;
