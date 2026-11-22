from importlib import import_module

"""只注册本项目适配入口；未完成接入的文献显式保留阻断原因。"""
METHODS = {
	"MSIH": { "folder": "methods/papers/MSIH", "kind": "hash" },
	"JFSE": { "folder": "methods/papers/Code_JFSE", "kind": "continuous" },
	"MDVAE": { "folder": "methods/papers/MDVAE", "kind": "continuous" },
	"DePro": { "folder": "methods/papers/DePro", "kind": "continuous" },
	"PuXIM": { "folder": "methods/papers/PuXIM", "kind": "continuous" },
	"TZSHML": { "folder": "methods/papers/TZSHML", "kind": "structured_hash" },
	"ZSDH_ACC": { "folder": "methods/papers/ZSDH_ACC", "kind": "hash" },
	"CSD": { "folder": "methods/papers/CSD", "blocked": "当前是 KIT-ML 动作检索，尚无本项目图文适配。" },
	"Uni-Retrieval": { "folder": "methods/papers/Uni-Retrieval", "blocked": "提示路径核心实现及固定图文训练尚未接入。" },
	"STNET": { "folder": "methods/papers/STNET", "blocked": "草图交互输入及核心实现尚未接入；不能用图文向量替代。" },
	"PZSH": { "folder": "methods/papers/PZSH", "blocked": "目前仅有 I2I 迁移接口，图文双向训练未获方案确认。" },
}
for name in ("IDGH", "DPBE", "DDSPH", "KDPH"):
	METHODS[name] = {
		"folder": "methods/hash/" + name, "blocked":
			"采用作者原始训练+固定三折迁移测试；作者数据包及迁移编码尚未接入，不能改为纯已见训练。"
	}


PREPARATION = {"features": "MSIH", "attributes": "TZSHML"}

def adapter(method):
	return import_module(METHODS[method]["folder"].replace("/", ".") + ".adapter")
