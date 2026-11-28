from typing import Protocol


class ModelProtocol(Protocol):
    def __init__(self):
        pass

    def update(self,observation,reward,terminated,truncated,info):
        pass

    def predict(self,observation):
        pass