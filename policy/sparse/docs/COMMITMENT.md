# sparse — Artifact Release Commitment

Submission: **sparse** (RoboDojo Agent Track)
Team: sparse-team (THU) | Contact: tyy24@mails.tsinghua.edu.cn

We commit to the following, as required by the RoboDojo "Evaluation Integrity and Anti-Gaming Protocols"
(sections "What to Submit for Evaluation" and "Open-Source Artifact for Verified Publication").

1. **Release within three days of leaderboard listing.** Within three days of sparse being listed on the
   leaderboard, we will publicly release through XPolicyLab the complete artifact that was evaluated:
   - the deployment code of the adapter (`policy/sparse`): harness, controller, perception services, tools;
   - all system prompts and prompt templates, the tool descriptions and the general skill library;
   - configuration files (`deploy.yml`, `config/agent.json`) and the pinned dependency lists;
   - model loading, inference, deployment and evaluation instructions under the unified RoboDojo interface;
   - the development and evaluation logs required by Section 5 of the Agent Track Rules.

2. **Third-party foundation model.** Planning uses a third-party closed-source model through its API. We do not
   release its weights or training code. We will publicly disclose the provider, the model identifier, the version
   information available to us, and the inference parameters (reasoning effort, output limit, tool-call settings).
   Where the provider does not allow pinning a version, we will say so, record the evaluation dates and the
   response-version metadata returned by the API, and report any provider-side change we detect to the Committee.

3. **No trained checkpoint.** sparse has no training stage and no team-trained or fine-tuned model. The two
   perception models (SAM3, FoundationStereo) are public third-party models used with their published weights; we
   release the exact sources, commits and file hashes rather than redistributing the weights.

4. **Frozen system.** The released artifact will be the same frozen system that was officially evaluated. We will
   not modify it during official evaluation, and will follow the Committee's instructions if any adjustment or
   re-evaluation is required.

5. **Credentials.** API keys and other credentials will not be published.

6. **Technical report.** We plan to publicly release a technical report describing the method by
   **7 January 2027**.

We understand that the submission is marked "Pending verification" until the complete artifacts have been released
and have passed review, and that the Committee may remove the submission if the required artifacts are not public
by the deadline.

Signed: sparse-team
Date: 6 December 2026
