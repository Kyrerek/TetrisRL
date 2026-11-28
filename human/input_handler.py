import pygame
from common.actions import Actions

class InputHandler:
    def __init__(self):
        self.active_keys = [] 

    def update(self, events):
        for event in events:
            if event.type == pygame.KEYDOWN:
                if event.key not in self.active_keys:
                    self.active_keys.append(event.key)
                    
            elif event.type == pygame.KEYUP:
                if event.key in self.active_keys:
                    self.active_keys.remove(event.key)

        if not self.active_keys:
            return self._get_action(None)
            
        newest_key = self.active_keys[-1]
        
        return self._get_action(newest_key)

    def _get_action(self, key_code):
        match key_code:
            case pygame.K_LEFT:
                return Actions.LEFT
            case pygame.K_RIGHT:
                return Actions.RIGHT
            case pygame.K_DOWN:
                return Actions.SOFT_DROP
            case pygame.K_UP:
                return Actions.ROTATE_CW
            case pygame.K_z:
                return Actions.ROTATE_CCW
            case pygame.K_SPACE:
                return Actions.HARD_DROP
            case pygame.K_c | pygame.K_LSHIFT:
                return Actions.HOLD
            case _:
                return Actions.NO_OP
