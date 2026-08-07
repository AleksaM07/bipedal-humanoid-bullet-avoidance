# Phase 2 Projectile Integration Plan

This document defines interfaces only. No projectile, collision, obstacle, or avoidance behavior is implemented in Phase 1.

Phase 2 should initialize from the completed natural Phase 1 locomotion checkpoint. Extend actor/critic observation schemas with fixed-K threat slots containing relative position/velocity, radius, mask, time to collision, predicted minimum clearance, and bounded frame history. Schema versioning must preserve a clear checkpoint migration path.

Add a separate projectile collision layer and a stable new termination reason. Extend curriculum after Phase 1 skills are retained: stationary natural locomotion validation, sparse single threats, varied trajectories, then multiple threats. Compare staged fine-tuning against a joint-training baseline using identical budgets.

Evaluation must report avoidance/task success and naturalness preservation relative to the Phase 1 checkpoint. The architecture may later compare staged fine-tuning and joint training, but must not assume CBF, MoE, residual policies, arm actuators, damage models, or sim-to-real without a separately approved Phase 2 task.
