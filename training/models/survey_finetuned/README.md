---
base_model: sentence-transformers/all-MiniLM-L6-v2
library_name: sentence-transformers
pipeline_tag: sentence-similarity
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:815
- loss:MultiLabelBCEWithLogitsLoss
widget:
- source_sentence: The great people I work with every day.
  sentences:
  - Facilities can sometimes be difficult to work with and communication is a struggle.  Emails
    and phone calls sometimes feel rude.
  - I do it regularly. The mission is something I truly believe in and if we can get
    passionate employees hired, I think we can make a difference in our community.
  - We are more reactive than proactive
- source_sentence: 'Being a caseworker is a good job because if you like working with
    children and families.  '
  sentences:
  - At my previous job I received no feedback and then when I finally received feedback
    from my boss she was very negative. My current supervisor is a complete 180 from
    that. I am given lots of positive and constructive feedback constantly.
  - I really like the monthly ACH updates. Thank you. Communication with Facilities
    could improve.
  - 'Its a great job for helping families and children when you are truly committed. '
- source_sentence: I think there is a disconnect between upper management and boots
    on the ground workers. See answer to question 4.
  sentences:
  - 'I think there needs to be better screening for permanency specialist. People
    often get hired and don''t fully understand the work they''ll be required to do.
    A lot of perm specialist have bad attitudes and are difficult to work with.  Perm
    specialist do not complete required task on their cases and are no prepared for
    court. The quality of perm specialist doing this very important job is questionable.   '
  - I love working at ACH
  - 'I believe supervisors should be compensated for their overtime. Supervisors are
    constantly on call and providing support to staff even on weekends and holidays,
    but we do not get any compensation for working extra hours. Personally, I am averaging
    40-50 hours of overtime every pay period due to trainings and other meetings and
    tasks needing to be completed outside of my regular work hours. I''m able to get
    paid extra for working CWOP, but that is not guaranteed. '
- source_sentence: It’s a nice place
  sentences:
  - 'My supervisor and program director are always supportive of me and my never ending
    questions. '
  - Very good place to work and good to employees
  - 'OCOK has a great vision and our families are benefitting so much from that. '
- source_sentence: 'Some of our directors are not responsive. There is a lack of diversity
    in directors that does not foster a trusting relationship.  '
  sentences:
  - The focus on the DEI committee is strictly about black and white and sprinkling
    other races/ethnicities here and there, just to save face. An equitable DEI would
    be making sure the focus is on all races/ethnicities. This committee looks like
    they are just checking boxes with other cultures.
  - HR is by far the least helpful department in the agency, and this is coming from
    someone in Training, the former least helpful department. There has been a sharp
    decline in the quality of work coming from them, with far more errors in their
    information and less helpful responses. It is very common to find errors in Paylocity
    for users' email addresses, names, positions, and other info, which is concerning
    because multiple other departments use the information they provide, such as IT
    and Finance.  In the past year, I have had to argue with HR to make a simple correction
    to one of my coworkers' email, constantly ask for corrections to previously mentioned
    inaccurate data, follow up on employee transfer notifications, and more. We have
    had to pull teeth to get access to necessary information, such as employee programs
    and IDs. HR can be very slow to update a transferred employee's info in Paylocity,
    which affects our reporting on training. We have had multiple employees ask for
    training exemptions based on injuries and disabilities, and HR has failed to provide
    us with necessary information, such as how long the exemption applies and which
    exact training is affected. They seem completely unaware on how a physical disability
    affects training requirements, which should not be the case for the department
    that approves these exemptions. There are more incidents I could add that would
    make this response even longer, but hopefully the point comes across.  The best
    member of HR right now is Tnai, who has been very helpful and generous in offering
    assistance. I am very appreciative of her involvement in resolving some of the
    previous issues. However, we shouldn't need to go directly to the chief to get
    any small change made.   I apologize for having such harsh words. I truly don't
    enjoy it. But the current state of HR is frankly inadequate for the needs of our
    agency. I try to be forgiving of mistakes, because we all make them and all deserve
    grace, but this is just too much. I have a seen multiple fantastic HR teams in
    our agency, and they were extremely helpful in issues that personally affected
    me and my department. I held a lot of respect for them. However, I wouldn't trust
    the current team with any personal or employment issue I had. I know the HR team
    can do much better, and I would like to see them improve a great deal in the next
    year.
  - The mission and the achievements of the agency.
---

# SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). It maps sentences & paragraphs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, text classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) <!-- at revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf -->
- **Maximum Sequence Length:** 256 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/UKPLab/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'max_seq_length': 256, 'do_lower_case': False, 'architecture': 'BertModel'})
  (1): Pooling({'word_embedding_dimension': 384, 'pooling_mode_cls_token': False, 'pooling_mode_mean_tokens': True, 'pooling_mode_max_tokens': False, 'pooling_mode_mean_sqrt_len_tokens': False, 'pooling_mode_weightedmean_tokens': False, 'pooling_mode_lasttoken': False, 'include_prompt': True})
  (2): Normalize()
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    'Some of our directors are not responsive. There is a lack of diversity in directors that does not foster a trusting relationship.  ',
    'The mission and the achievements of the agency.',
    "HR is by far the least helpful department in the agency, and this is coming from someone in Training, the former least helpful department. There has been a sharp decline in the quality of work coming from them, with far more errors in their information and less helpful responses. It is very common to find errors in Paylocity for users' email addresses, names, positions, and other info, which is concerning because multiple other departments use the information they provide, such as IT and Finance.  In the past year, I have had to argue with HR to make a simple correction to one of my coworkers' email, constantly ask for corrections to previously mentioned inaccurate data, follow up on employee transfer notifications, and more. We have had to pull teeth to get access to necessary information, such as employee programs and IDs. HR can be very slow to update a transferred employee's info in Paylocity, which affects our reporting on training. We have had multiple employees ask for training exemptions based on injuries and disabilities, and HR has failed to provide us with necessary information, such as how long the exemption applies and which exact training is affected. They seem completely unaware on how a physical disability affects training requirements, which should not be the case for the department that approves these exemptions. There are more incidents I could add that would make this response even longer, but hopefully the point comes across.  The best member of HR right now is Tnai, who has been very helpful and generous in offering assistance. I am very appreciative of her involvement in resolving some of the previous issues. However, we shouldn't need to go directly to the chief to get any small change made.   I apologize for having such harsh words. I truly don't enjoy it. But the current state of HR is frankly inadequate for the needs of our agency. I try to be forgiving of mistakes, because we all make them and all deserve grace, but this is just too much. I have a seen multiple fantastic HR teams in our agency, and they were extremely helpful in issues that personally affected me and my department. I held a lot of respect for them. However, I wouldn't trust the current team with any personal or employment issue I had. I know the HR team can do much better, and I would like to see them improve a great deal in the next year.",
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.9776, 0.9826],
#         [0.9776, 1.0000, 0.9551],
#         [0.9826, 0.9551, 1.0000]])
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 815 training samples
* Columns: <code>sentence_0</code> and <code>label</code>
* Approximate statistics based on the first 815 samples:
  |         | sentence_0                                                                         | label                               |
  |:--------|:-----------------------------------------------------------------------------------|:------------------------------------|
  | type    | string                                                                             | list                                |
  | details | <ul><li>min: 3 tokens</li><li>mean: 38.24 tokens</li><li>max: 256 tokens</li></ul> | <ul><li>size: 26 elements</li></ul> |
* Samples:
  | sentence_0                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | label                                       |
  |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------|
  | <code>I am not always sure how money and donations are allocated however I have heard about kids recently in shelter and in care not having proper clothes, coats and shoes.  That is very bothersome if they/Dev is responsible for bringing in gifts or monetary funds in to provide for kids in care.  This in my opinion should never be an issue. Referring our employees to other nonprofits to get things our own kids in care need seems to be a big issue to me. I would think we as a lead agency should be the one helping other agencies and providing for kids needs not the other way around.</code> | <code>[0.0, 0.0, 0.0, 0.0, 0.0, ...]</code> |
  | <code>i do not feel like the issues i experience will be addressed or handled in the appropriate manner</code>                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | <code>[0.0, 0.0, 0.0, 0.0, 0.0, ...]</code> |
  | <code>I definitely trust the ones for my department.</code>                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | <code>[0.0, 0.0, 0.0, 0.0, 0.0, ...]</code> |
* Loss: <code>__main__.MultiLabelBCEWithLogitsLoss</code>

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `num_train_epochs`: 4
- `multi_dataset_batch_sampler`: round_robin

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `overwrite_output_dir`: False
- `do_predict`: False
- `eval_strategy`: no
- `prediction_loss_only`: True
- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `per_gpu_train_batch_size`: None
- `per_gpu_eval_batch_size`: None
- `gradient_accumulation_steps`: 1
- `eval_accumulation_steps`: None
- `torch_empty_cache_steps`: None
- `learning_rate`: 5e-05
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `max_grad_norm`: 1
- `num_train_epochs`: 4
- `max_steps`: -1
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: {}
- `warmup_ratio`: 0.0
- `warmup_steps`: 0
- `log_level`: passive
- `log_level_replica`: warning
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `save_safetensors`: True
- `save_on_each_node`: False
- `save_only_model`: False
- `restore_callback_states_from_checkpoint`: False
- `no_cuda`: False
- `use_cpu`: False
- `use_mps_device`: False
- `seed`: 42
- `data_seed`: None
- `jit_mode_eval`: False
- `use_ipex`: False
- `bf16`: False
- `fp16`: False
- `fp16_opt_level`: O1
- `half_precision_backend`: auto
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `local_rank`: 0
- `ddp_backend`: None
- `tpu_num_cores`: None
- `tpu_metrics_debug`: False
- `debug`: []
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_prefetch_factor`: None
- `past_index`: -1
- `disable_tqdm`: False
- `remove_unused_columns`: True
- `label_names`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `fsdp`: []
- `fsdp_min_num_params`: 0
- `fsdp_config`: {'min_num_params': 0, 'xla': False, 'xla_fsdp_v2': False, 'xla_fsdp_grad_ckpt': False}
- `fsdp_transformer_layer_cls_to_wrap`: None
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `deepspeed`: None
- `label_smoothing_factor`: 0.0
- `optim`: adamw_torch
- `optim_args`: None
- `adafactor`: False
- `group_by_length`: False
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `skip_memory_metrics`: True
- `use_legacy_prediction_loop`: False
- `push_to_hub`: False
- `resume_from_checkpoint`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_private_repo`: None
- `hub_always_push`: False
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `include_inputs_for_metrics`: False
- `include_for_metrics`: []
- `eval_do_concat_batches`: True
- `fp16_backend`: auto
- `push_to_hub_model_id`: None
- `push_to_hub_organization`: None
- `mp_parameters`: 
- `auto_find_batch_size`: False
- `full_determinism`: False
- `torchdynamo`: None
- `ray_scope`: last
- `ddp_timeout`: 1800
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `dispatch_batches`: None
- `split_batches`: None
- `include_tokens_per_second`: False
- `include_num_input_tokens_seen`: False
- `neftune_noise_alpha`: None
- `optim_target_modules`: None
- `batch_eval_metrics`: False
- `eval_on_start`: False
- `use_liger_kernel`: False
- `eval_use_gather_object`: False
- `average_tokens_across_devices`: False
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: round_robin
- `router_mapping`: {}
- `learning_rate_mapping`: {}

</details>

### Framework Versions
- Python: 3.12.3
- Sentence Transformers: 5.1.1
- Transformers: 4.48.0.dev0
- PyTorch: 2.5.1+cpu
- Accelerate: 1.10.1
- Datasets: 2.19.1
- Tokenizers: 0.21.0

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->