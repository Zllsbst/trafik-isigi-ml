"""Sabit zamanlı kontrol (baz yöntem): kavşağın ağ dosyasındaki kendi programı çalışır."""


class FixedTimeController:
    """Sabit zamanlı kontrol: kavşağın net.xml'deki kendi programı (33/6/33/6 sn) çalışır, eylem yok sayılır."""
    name = "sabit_zamanli"
    fixed_ts = True  # SUMO-RL eylemi yok sayar, tlLogic programı aynen uygulanır

    def reset(self, env):
        pass

    def act(self, obs, env):
        return 0  # kullanılmaz

    def params(self):
        return {"program": "net.xml tlLogic (değiştirilmedi)"}
