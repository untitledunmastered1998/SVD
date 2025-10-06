#!/bin/bash

export CUDA_VISIBLE_DEVICES=1

anime_character=1

if [ ${anime_character} -eq 1 ]
then
  fused_model="/home/ubuntu/hf_ckpt/sd_1_5/"
  expdir="keypose_1e1"

  keypose_condition='/home/ubuntu/project/CIFC-SubOrth/datasets/dogA_catA_dogB.jpg'
  keypose_adaptor_weight=0.1
  sketch_condition=''
  sketch_adaptor_weight=1.0

  context_prompt='two dogs and a cat are standing near a forest, 4K, high quality, high resolution, best quality'
  context_neg_prompt='longbody, lowres, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality'

  region1_prompt='[a <dog1> <dog2>, standing near a forest, 4K, high quality, high resolution, best quality]'
  region1_neg_prompt="[${context_neg_prompt}]"
  region1='[160, 76, 505, 350]'

  region2_prompt='[a <cat1> <cat2>, standing near a forest, 4K, high quality, high resolution, best quality]'
  region2_neg_prompt="[${context_neg_prompt}]"
  region2='[162, 370, 500, 685]'

  region5_prompt='[a <dog3> <dog4>, standing near a forest, 4K, high quality, high resolution, best quality]'
  region5_neg_prompt="[${context_neg_prompt}]"
  region5='[134, 666, 512, 1005]'

  prompt_rewrite="${region1_prompt}-*-${region1_neg_prompt}-*-${region1}|${region2_prompt}-*-${region2_neg_prompt}-*-${region2}|${region5_prompt}-*-${region5_neg_prompt}-*-${region5}"

  START_SEED=1
  END_SEED=50

  # ==================== 修改部分：嵌套循环遍历 blending_scale_self 和 blending_scale_cross ====================
  # 定义要遍历的 blending_scale 值列表
  BLENDING_SELF_VALUES="0.0 0.1 0.2 0.3 0.4 0.5"

  BLENDING_CROSS_VALUES="0.0 0.1 0.2 0.3 0.4 0.5"

  # 外层循环，遍历 blending_scale_self
  for BLENDING_SCALE_SELF in ${BLENDING_SELF_VALUES}
  do
    # 内层循环，遍历 blending_scale_cross
    for BLENDING_SCALE_CROSS in ${BLENDING_CROSS_VALUES}
    do
      echo "=========================================================="
      echo "Starting run for self: ${BLENDING_SCALE_SELF}, cross: ${BLENDING_SCALE_CROSS}"
      echo "=========================================================="

      # 为每个参数组合创建一个独立的保存目录
      SAVE_DIR_FOR_COMBO="results/multi-concept/${expdir}/self_${BLENDING_SCALE_SELF}_cross_${BLENDING_SCALE_CROSS}"
      echo "Results will be saved to: ${SAVE_DIR_FOR_COMBO}"
      
      # 最内层循环，遍历每一个 SEED 值
      for (( SEED=${START_SEED}; SEED<=${END_SEED}; SEED++ ))
      do
        echo "Generating with seed: ${SEED} for self: ${BLENDING_SCALE_SELF}, cross: ${BLENDING_SCALE_CROSS}"
        python isolated_region_sampling.py \
          --pretrained_model=${fused_model} \
          --sketch_adaptor_weight=${sketch_adaptor_weight}\
          --sketch_condition=${sketch_condition} \
          --keypose_adaptor_weight=${keypose_adaptor_weight}\
          --keypose_condition=${keypose_condition} \
          --save_dir="${SAVE_DIR_FOR_COMBO}" \
          --prompt="${context_prompt}" \
          --negative_prompt="${context_neg_prompt}" \
          --prompt_rewrite="${prompt_rewrite}" \
          --suffix="seed_${SEED}" \
          --seed=${SEED} \
          --blending_scale_self=${BLENDING_SCALE_SELF} \
          --blending_scale_cross=${BLENDING_SCALE_CROSS}
      done
      
      echo "Finished generating images for self: ${BLENDING_SCALE_SELF}, cross: ${BLENDING_SCALE_CROSS}"
    done
  done
  # ========================================================================================================

  echo "All runs for all blending scale combinations are complete."

fi