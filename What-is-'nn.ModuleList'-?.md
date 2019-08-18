`nn.Module`은 기본 클래스이다<sup>[1]</sup>. 모델을 설계 할때 항상 상속 받아야 한다.
  
nn.ModuleList는 nn.Module을 리스트로 받는다. 리스트에 자료형을 담듯이 nn.Module을 담는다.
nn.ModuleList는 `forward()` 메소드가 없다. 리스트 안에 들어 있는 nn.Module간에 연결고리가 없다.  
  
그렇다면 파이썬 리스트에 담지 nn.ModuleList에 왜 담을까??  
`Pytorch is “aware” of the existence of the nn.Module's inside an nn.ModuleList`<sup>[2]</sup>
  
  

아래와 같이 사용이 가능하다. 파이썬 리스트 처럼 ( )를 이용해 인덱싱이 가능하며, iterable 하여 enumerate랑 같이 사용이 가능하다.  
```python
class MyModule(nn.Module):
    def __init__(self):
        super(MyModule, self).__init__()
        self.linears = nn.ModuleList([nn.Linear(10, 10) for i in range(10)])

    def forward(self, x):
        # ModuleList can act as an iterable, or be indexed using ints
        for i, l in enumerate(self.linears):
            x = self.linears[i // 2](x) + l(x)
        return x
```
```python
class L2Norm(nn.Module):
    def __init__(self,n_channels, scale):
        super(L2Norm,self).__init__()
        self.n_channels = n_channels
        self.gamma = scale or None
        self.eps = 1e-10
        self.weight = nn.Parameter(torch.Tensor(self.n_channels))
        self.reset_parameters()

    def reset_parameters(self):
        init.constant_(self.weight,self.gamma)

    def forward(self, x):
        norm = x.pow(2).sum(dim=1, keepdim=True).sqrt()+self.eps
        #x /= norm
        x = torch.div(x,norm)
        out = self.weight.unsqueeze(0).unsqueeze(2).unsqueeze(3).expand_as(x) * x
        return out
```
  
[TODO]  
`nn.ModuleDict`  






[Reference]  
[1] https://pytorch.org/docs/stable/nn.html  
[2] https://discuss.pytorch.org/t/when-should-i-use-nn-modulelist-and-when-should-i-use-nn-sequential/5463/3
https://github.com/amdegroot/ssd.pytorch/blob/master/layers/modules/l2norm.py