`nn.Module`은 기본 클래스이다. 모델을 설계 할때 항상 상속 받아야 한다.
  
nn.ModuleList는 nn.Module을 리스트로 받는다. 리스트에 자료형을 담듯이 nn.Module을 담는다.
nn.ModuleList는 `forward()` 메소드가 없다. 리스트 안에 들어 있는 nn.Module간에 연결고리가 없다.  
  
그렇다면 파이썬 리스트에 담지 nn.ModuleList에 왜 담을까??  
`Pytorch is “aware” of the existence of the nn.Module's inside an nn.ModuleList`
  
  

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

[TODO]  
`nn.ModuleDict`  






[Reference]  
https://pytorch.org/docs/stable/nn.html  
https://discuss.pytorch.org/t/when-should-i-use-nn-modulelist-and-when-should-i-use-nn-sequential/5463/3