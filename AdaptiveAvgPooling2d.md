pooling의 사이즈가 `(input_size + target_size - 1)//target_size`로 결정된다. 즉, 반올림.  
output 사이즈는 input 사이즈와 동일하다. 피처 갯수도 동일.  


[Refer]  
https://pytorch.org/docs/master/nn.html#torch.nn.AdaptiveAvgPool2d
https://discuss.pytorch.org/t/what-is-adaptiveavgpool2d/26897