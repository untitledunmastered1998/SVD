import argparse
import hashlib
import json
import os.path
import re
import types
import torch
from diffusers import DPMSolverMultistepScheduler
from diffusers.models import T2IAdapter
from PIL import Image
from torch import nn
from typing import Optional, List, Dict
from lib.pipelines.pipeline_isolated_region import RegionallyT2IAdapterPipeline


def merge_new_concepts_(embedding_list, concept_list, tokenizer, text_encoder):
    def add_new_concept(concept_name, embedding):
        new_token_names = [
            f'<new{start_idx + layer_id}>'
            for layer_id in range(NUM_CROSS_ATTENTION_LAYERS)
        ]
        num_added_tokens = tokenizer.add_tokens(new_token_names)
        assert num_added_tokens == NUM_CROSS_ATTENTION_LAYERS
        new_token_ids = [
            tokenizer.convert_tokens_to_ids(token_name)
            for token_name in new_token_names
        ]

        text_encoder.resize_token_embeddings(len(tokenizer))
        token_embeds = text_encoder.get_input_embeddings().weight.data

        token_embeds[new_token_ids] = token_embeds[new_token_ids].copy_(embedding[concept_name])

        embedding_features.update({concept_name: embedding[concept_name]})

        return start_idx + NUM_CROSS_ATTENTION_LAYERS, new_token_ids, new_token_names

    embedding_features = {}
    new_concept_cfg = {}

    start_idx = 0

    NUM_CROSS_ATTENTION_LAYERS = 16

    for idx, (embedding, concept) in enumerate(zip(embedding_list, concept_list)):
        concept_names = concept['replace_mapping'].split(' ')

        for concept_name in concept_names:
            if not concept_name.startswith('<'):
                continue
            else:
                assert concept_name in embedding, 'check the config, the provide concept name is not in the lora model'
            start_idx, new_token_ids, new_token_names = add_new_concept(concept_name, embedding)
            new_concept_cfg.update({
                concept_name: {
                    'concept_token_names': new_token_names
                }
            })
    return embedding_features, new_concept_cfg

def set_active_lora_task_for_text_encoder(text_encoder: nn.Module, task_id: Optional[int]):
    """
    Traverse all modules of the Text Encoder and set the active task_id for MultiConceptLoRALinearLayer.
    """
    for module in text_encoder.modules():
        if isinstance(module, MultiConceptLoRALinearLayer):
            module.set_active_task(task_id)


class MultiLoRALinearLayer(nn.Module):
    def __init__(self, name, original_module, weights, alpha=1.0, rank=4, method='none'):
        super().__init__()

        self.name = name
        self.method = method
        self.compose=len(weights)
        self.lora_down=nn.ModuleList([])
        self.lora_up=nn.ModuleList([])

        for i in range(len(weights)):
            if original_module.__class__.__name__ == 'Conv2d':
                in_channels, out_features= original_module.in_channels, original_module.out_channels
                lora_down = torch.nn.Conv2d(in_channels, rank, (1, 1), bias=False)
                lora_up = torch.nn.Conv2d(rank, out_features, (1, 1), bias=False)
            else:
                in_features, out_features = original_module.in_features, original_module.out_features
                lora_down = nn.Linear(in_features, rank, bias=False).requires_grad_(False)
                lora_down.weight.data.copy_(weights[i][name+'.lora_down.weight'])
                lora_up = nn.Linear(rank, out_features, bias=False).requires_grad_(False)
                lora_up.weight.data.copy_(weights[i][name+'.lora_up.weight'])
            self.lora_down.append(lora_down)
            self.lora_up.append(lora_up)

        self.register_buffer('alpha', torch.tensor(alpha))
        self.original_forward = original_module.forward
        original_module.forward = self.forward


    def forward(self, hidden_states, task_id=None):
        original_output = self.original_forward(hidden_states)

        # If there is an active LoRA task, calculate the LoRA output and add it
        if task_id is not None and task_id < self.compose:
            return original_output + self.alpha*self.lora_up[task_id](self.lora_down[task_id](hidden_states))
        else:
            # If there is no active task, return the original output directly
            return original_output


class MultiConceptLoRALinearLayer(nn.Module):
    def __init__(self, original_module: nn.Linear, task_lora_weights: List[Dict[str, torch.Tensor]], alpha: float = 1.0):
        super().__init__()
        self.original_module = original_module
        self.alpha = alpha
        
        # Use ModuleList to properly manage LoRA weights for all tasks
        self.lora_down_weights = nn.ModuleList()
        self.lora_up_weights = nn.ModuleList()

        # Iterate through the weights of all incoming tasks
        for task_weights in task_lora_weights:
            # task_weights should be a dictionary, e.g., {'lora_down.weight': tensor, 'lora_up.weight': tensor}
            down_w = task_weights['lora_down.weight']
            up_w = task_weights['lora_up.weight']

            rank, in_features = down_w.shape
            out_features, _ = up_w.shape
            
            # Create linear layers that match the shape of the loaded weights
            lora_down = nn.Linear(in_features, rank, bias=False)
            lora_up = nn.Linear(rank, out_features, bias=False)

            # Assign the loaded weights to the newly created layers
            lora_down.weight.data = down_w
            lora_up.weight.data = up_w
            
            # Add the layers to ModuleList
            self.lora_down_weights.append(lora_down.to(original_module.weight.device))
            self.lora_up_weights.append(lora_up.to(original_module.weight.device))

        # Current active task index, None means no LoRA is used
        self.active_task_idx: Optional[int] = None

    def set_active_task(self, task_id: Optional[int]):
        """Set the task ID to use for the current forward pass"""
        self.active_task_idx = task_id

    def forward(self, hidden_states: torch.Tensor):
        # First, compute the output of the original module
        original_output = self.original_module(hidden_states)

        # If there is an active LoRA task, calculate the LoRA output and add it
        if self.active_task_idx is not None and self.active_task_idx < len(self.lora_down_weights):
            lora_down = self.lora_down_weights[self.active_task_idx]
            lora_up = self.lora_up_weights[self.active_task_idx]
            
            lora_output = lora_up(lora_down(hidden_states)) * self.alpha
            return original_output + lora_output
        else:
            # If there is no active task, return the original output directly
            return original_output


def inject_multiconcept_lora_to_text_encoder(text_encoder, text_encoder_lora_list, alpha=0.8):
    """
    Inject multi-concept LoRA weights into the Text Encoder.

    Args:
        text_encoder: The original CLIPTextModel.
        text_encoder_lora_list: List containing LoRA weights for all tasks.
                                Format: [{'layer.sub.lora_down.weight': tensor, ...}, {'layer.sub.lora_down.weight': tensor, ...}]
    """
    
    # Iterate through all layers that need to be replaced
    for name, module in text_encoder.named_modules():
        if module.__class__.__name__ == 'CLIPAttention': # Locate the self-attention block
            for proj_name, proj_module in module.named_children():
                if proj_module.__class__.__name__ == 'Linear' and proj_name in ['k_proj', 'v_proj', 'q_proj', 'out_proj']:
                    
                    # For the current Linear layer (e.g., layers.8.self_attn.k_proj), 
                    # we need to collect the corresponding LoRA weights from all tasks
                    target_name_prefix = f'{name}.{proj_name}'
                    
                    task_lora_weights = []
                    for task_lora_state_dict in text_encoder_lora_list:
                        weights_for_this_layer = {
                            'lora_down.weight': task_lora_state_dict[f'{target_name_prefix}.lora_down.weight'],
                            'lora_up.weight': task_lora_state_dict[f'{target_name_prefix}.lora_up.weight']
                        }
                        task_lora_weights.append(weights_for_this_layer)
                    
                    # Create our multi-concept LoRA layer
                    new_lora_layer = MultiConceptLoRALinearLayer(proj_module, task_lora_weights, alpha=alpha)
                    
                    # Replace the original linear layer
                    setattr(module, proj_name, new_lora_layer)
    print("Successfully injected MultiConceptLoRALinearLayer into the Text Encoder.")


def parse_new_concepts(concept_cfg):
    """
    Parse the concept configuration file and establish concept-to-task mapping
    Returns:
        embedding_1_list, embedding_2_list, unet_list, text_unet_list: Weight lists
        concept_list: Concept configuration list
        concept_to_task_mapping: Mapping dictionary from replacement tokens to task indices
    """
    with open(concept_cfg, 'r') as f:
        concept_list = json.load(f)

    model_paths = [concept['lora_path'] for concept in concept_list]
    
    # Create a concept-to-task mapping dictionary
    concept_to_task_mapping = {}
    
    for task_idx, concept in enumerate(concept_list):
        # Extract all replacement tokens from replace_mapping
        replace_mapping = concept.get('replace_mapping', '')
        # Use regex to extract all tokens in <xxx> format
        tokens = re.findall(r'<([^>]+)>', replace_mapping)
        
        # Establish a mapping from each token to task_idx
        for token in tokens:
            concept_to_task_mapping[f'<{token}>'] = task_idx
    
    print(f"Concept to Task Mapping: {concept_to_task_mapping}")

    embedding_1_list = []
    embedding_2_list = []
    unet_list = []
    text_unet_list = []
    
    for model_path in model_paths:
        model = torch.load(model_path)['params']

        if 'new_concept_embedding' in model and len(model['new_concept_embedding']) != 0:
            embedding_1_list.append(model['new_concept_embedding'])
        else:
            embedding_1_list.append(None)
        if 'new_concept_embedding_2' in model and len(model['new_concept_embedding_2']) != 0:
            embedding_2_list.append(model['new_concept_embedding_2'])
        else:
            embedding_2_list.append(None)
        if 'unet' in model and len(model['unet']) != 0:
            unet_list.append(model['unet'])
        else:
            unet_list.append(None)
        if 'text_encoder' in model and len(model['text_encoder']) != 0:
            text_unet_list.append(model['text_encoder'])
        else:
            text_unet_list.append(None)

    return embedding_1_list, embedding_2_list, unet_list, text_unet_list, concept_list, concept_to_task_mapping

def extract_concepts_from_prompt(prompt_text, concept_mapping):
    """
    Extract concept tokens from the prompt and return the corresponding task index
    Args:
        prompt_text: Prompt string containing concept tokens
        concept_mapping: Mapping dictionary from concept to task index
    Returns:
        task_indices: Set of task indices used
        concepts_found: List of concept tokens found
    """
    # Find all tokens in <xxx> format
    tokens_in_prompt = re.findall(r'<[^>]+>', prompt_text)
    
    # Iterate through the found tokens
    for token in tokens_in_prompt:
        # Check if the token exists in the mapping
        if token in concept_mapping:
            # Found the first valid concept token, immediately return its task_id
            # This is based on the assumption: all tokens in this region belong to the same task
            return concept_mapping[token]
    
    # If no concept token is found after iterating through all, return None
    raise None

def sample_image_with_concept_mapping(pipe,
    input_prompt,
    concept_to_task_mapping,
    input_neg_prompt=None,
    generator=None,
    num_inference_steps=50,
    guidance_scale=7.5,
    sketch_adaptor_weight=1.0,
    region_sketch_adaptor_weight='',
    keypose_adaptor_weight=1.0,
    region_keypose_adaptor_weight='',
    **extra_kargs
):
    """
    Enhanced sampling function that supports dynamic weight selection based on concepts in the prompt
    """
    # Analyze the concepts used in each region
    region_task_mapping = []
    
    for prompt_data in input_prompt:
        main_prompt, region_collection = prompt_data
        
        # Analyze each region
        region_info = []
        for region_prompt, neg_prompt, pos in region_collection:
            task = extract_concepts_from_prompt(region_prompt, concept_to_task_mapping)
            region_info.append({
                'prompt': region_prompt,
                'position': pos,
                'task_indices': task
            })
            print(f"Region prompt: {region_prompt[:50]}... -> Tasks: {task}")
        
        region_task_mapping.append({
            'region_infos': region_info
        })
    
    extra_kargs['region_task_mapping'] = region_task_mapping

    keypose_condition = extra_kargs.pop('keypose_condition')
    if keypose_condition is not None:
        keypose_adapter_input = [keypose_condition] * len(input_prompt)
    else:
        keypose_adapter_input = None

    sketch_condition = extra_kargs.pop('sketch_condition')
    if sketch_condition is not None:
        sketch_adapter_input = [sketch_condition] * len(input_prompt)
    else:
        sketch_adapter_input = None

    images = pipe(
        prompt=input_prompt,
        negative_prompt=input_neg_prompt,
        keypose_adapter_input=keypose_adapter_input,
        keypose_adaptor_weight=keypose_adaptor_weight,
        region_keypose_adaptor_weight=region_keypose_adaptor_weight,
        sketch_adapter_input=sketch_adapter_input,
        sketch_adaptor_weight=sketch_adaptor_weight,
        region_sketch_adaptor_weight=region_sketch_adaptor_weight,
        generator=generator,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        **extra_kargs).images
    
    return images

def build_model_with_mapping(pretrained_model, device, args):
    """
    Build the model and establish concept mapping
    """
    pipe = RegionallyT2IAdapterPipeline.from_pretrained(
                                    pretrained_model, 
                                    scheduler=DPMSolverMultistepScheduler.from_pretrained(
                                    pretrained_model, 
                                    torch_dtype=torch.float16,
                                    subfolder='scheduler')).to(device)
    
    # Parse concepts and get the mapping
    embedding_1_list, embedding_2_list, unet_list, text_unet_list, concept_list, concept_to_task_mapping = parse_new_concepts(args.concept_cfg)

    _, new_concept_cfg = merge_new_concepts_(embedding_1_list, concept_list, pipe.tokenizer, pipe.text_encoder)

    pipe.set_new_concept_cfg(new_concept_cfg)
    pipe.keypose_adapter = T2IAdapter.from_pretrained('TencentARC/t2iadapter_openpose_sd14v1', torch_dtype=torch.float16).to(device)
    pipe.sketch_adapter = T2IAdapter.from_pretrained('TencentARC/t2iadapter_sketch_sd14v1', torch_dtype=torch.float16).to(device)

    # Create MultiLoRA layers, passing in task mapping information
    if any(text_unet_list): # Only inject when at least one task contains Text Encoder LoRA
        inject_multiconcept_lora_to_text_encoder(pipe.text_encoder, text_unet_list, args.alpha)

    for name, module in pipe.unet.named_modules():
        if module.__class__.__name__ == 'Attention':
            for child_name, child_module in module.named_modules():
                if child_module.__class__.__name__ == 'Linear' or (child_module.__class__.__name__ == 'Conv2d' and child_module.kernel_size == (1, 1)):
                    lora_module = MultiLoRALinearLayer(name + '.' + child_name, child_module, unet_list, alpha=args.alpha, method=args.method).to('cuda')

    return pipe, concept_to_task_mapping


def prepare_text(prompt, region_prompts, height, width):
    """Keep the original prepare_text function unchanged"""
    region_collection = []

    regions = region_prompts.split('|')

    for region in regions:
        if region == '':
            break
        prompt_region, neg_prompt_region, pos = region.split('-*-')
        prompt_region = prompt_region.replace('[', '').replace(']', '')
        neg_prompt_region = neg_prompt_region.replace('[', '').replace(']', '')
        pos = eval(pos)
        if len(pos) == 0:
            pos = [0, 0, 1, 1]
        else:
            pos[0], pos[2] = pos[0] / height, pos[2] / height
            pos[1], pos[3] = pos[1] / width, pos[3] / width

        region_collection.append((prompt_region, neg_prompt_region, pos))

    return (prompt, region_collection)

def parse_args():
    parser = argparse.ArgumentParser('', add_help=False)
    parser.add_argument('--pretrained_model', default='/home/ubuntu/hf_ckpt/sd_1_5/', type=str)
    parser.add_argument('--sketch_condition', default=None, type=str)
    parser.add_argument('--sketch_adaptor_weight', default=1.0, type=float)
    parser.add_argument('--region_sketch_adaptor_weight', default='', type=str)
    parser.add_argument('--keypose_condition', default='/home/ubuntu/project/CIFC-SubOrth/datasets/dogA_catA_dogB.jpg', type=str)
    parser.add_argument('--keypose_adaptor_weight', default=1.0, type=float)
    parser.add_argument('--region_keypose_adaptor_weight', default='', type=str)
    parser.add_argument('--save_dir', default='results/multi-concept/isolated_try', type=str)
    parser.add_argument('--prompt', default='photo of a toy', type=str)
    parser.add_argument('--negative_prompt', default='', type=str)
    parser.add_argument('--prompt_rewrite', default='', type=str)
    parser.add_argument('--method', default='isolated', type=str)
    parser.add_argument('--seed', default=16141, type=int)
    parser.add_argument('--suffix', default='', type=str)
    parser.add_argument('--alpha', type=float, default=0.8)
    parser.add_argument('--blending_scale_self', type=float, default=0.1)
    parser.add_argument('--blending_scale_cross', type=float, default=0.1)
    parser.add_argument('--concept_cfg', type=str, default='./datasets/data_cfgs/task10.json')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # Build the model and get the concept mapping
    pipe, concept_to_task_mapping = build_model_with_mapping(args.pretrained_model, device, args)

    pipe.text_encoder.set_active_task = types.MethodType(set_active_lora_task_for_text_encoder, pipe.text_encoder)
    print("Successfully attached 'set_active_task' method to text encoder.")

    if args.sketch_condition is not None and os.path.exists(args.sketch_condition):
        sketch_condition = Image.open(args.sketch_condition).convert('L')
        width_sketch, height_sketch = sketch_condition.size
        print('use sketch condition')
    else:
        sketch_condition, width_sketch, height_sketch = None, 0, 0
        print('skip sketch condition')

    if args.keypose_condition is not None and os.path.exists(args.keypose_condition):
        keypose_condition = Image.open(args.keypose_condition).convert('RGB')
        width_pose, height_pose = keypose_condition.size
        print('use pose condition')
    else:
        keypose_condition, width_pose, height_pose = None, 0, 0
        print('skip pose condition')

    if width_sketch != 0 and width_pose != 0:
        assert width_sketch == width_pose and height_sketch == height_pose, 'conditions should be same size'
    width, height = max(width_pose, width_sketch), max(height_pose, height_sketch)

    kwargs = {
        'sketch_condition': sketch_condition,
        'keypose_condition': keypose_condition,
        'height': height,
        'width': width,
        'blending_scale_self': args.blending_scale_self,
        'blending_scale_cross': args.blending_scale_cross,
    }

    prompts = [args.prompt]
    prompts_rewrite = [args.prompt_rewrite]
    input_prompt = [prepare_text(p, p_w, height, width) for p, p_w in zip(prompts, prompts_rewrite)]
    save_prompt = input_prompt[0][0]

    # Use the new sampling function, passing in the concept mapping
    image = sample_image_with_concept_mapping(
        pipe,
        input_prompt=input_prompt,
        concept_to_task_mapping=concept_to_task_mapping,
        input_neg_prompt=[args.negative_prompt] * len(input_prompt),
        generator=torch.Generator(device).manual_seed(args.seed),
        sketch_adaptor_weight=args.sketch_adaptor_weight,
        region_sketch_adaptor_weight=args.region_sketch_adaptor_weight,
        keypose_adaptor_weight=args.keypose_adaptor_weight,
        region_keypose_adaptor_weight=args.region_keypose_adaptor_weight,
        **kwargs)

    print(f'save to: {args.save_dir}')

    # Save image and configuration...

    configs = [
        f'pretrained_model: {args.pretrained_model}\n',
        f'context_prompt: {args.prompt}\n', f'neg_context_prompt: {args.negative_prompt}\n',
        f'sketch_condition: {args.sketch_condition}\n', f'sketch_adaptor_weight: {args.sketch_adaptor_weight}\n',
        f'region_sketch_adaptor_weight: {args.region_sketch_adaptor_weight}\n',
        f'keypose_condition: {args.keypose_condition}\n', f'keypose_adaptor_weight: {args.keypose_adaptor_weight}\n',
        f'region_keypose_adaptor_weight: {args.region_keypose_adaptor_weight}\n', f'random seed: {args.seed}\n',
        f'prompt_rewrite: {args.prompt_rewrite}\n'
    ]
    hash_code = hashlib.sha256(''.join(configs).encode('utf-8')).hexdigest()[:8]

    save_prompt = save_prompt.replace(' ', '_')
    save_name = f'{save_prompt}---{args.suffix}---{hash_code}.png'
    save_dir = os.path.join(args.save_dir)
    save_path = os.path.join(save_dir, save_name)
    save_config_path = os.path.join(save_dir, save_name.replace('.png', '.txt'))

    os.makedirs(save_dir, exist_ok=True)
    image[0].save(os.path.join(save_dir, save_name))