import numpy as np 
arr = np.arange(0, 10, 1)
print (arr) 

# 这里 -1 表示“自动计算列数”
reshaped = arr.reshape((-1,2))
print(reshaped)

s="This is a comment"
s = s.split("#", 1)[0]
print(s)
