"""可独立复制到实验端的 v1 完成通知。仅用 Python 标准库，不连接数据库。"""
import base64,hashlib,json,os,uuid
from pathlib import Path


def emit_fold(folder,network,batch,method,mode,result,run,stage='正式',supplement=None):
    """在评分器验收通过后原子发布一折原始结果和运行证据。"""
    def attachment(path):
        """将文件按原字节封装以保留签名。"""
        return base64.b64encode(Path(path).read_bytes()).decode()
    record=json.loads(Path(result).read_bytes())
    if not record['complete'] or not record['main_complete']:
        raise ValueError('评分未完成')
    packet=dict(version=1,network=network,batch=batch,method=method,mode=mode,stage=stage,
                location=str(Path(result).resolve()),run=attachment(run),result=attachment(result))
    if not supplement and record.get('supplementary',{}).get('status')=='complete':
        supplement=Path(result).parent/'supplement/results.json'
    if supplement:
        path=Path(supplement)
        packet['supplement']=attachment(path)
        packet['assets']={}
        for items in json.loads(path.read_bytes())['directions'].values():
            for row in [items['pure_unseen_gallery'],items['exclude_train_and_checks'],*items['per_unseen_class'].values()]:
                if row['queries']:
                    name=row['per_query']
                    if Path(name).name!=name or not name.endswith('.npz'):raise ValueError('逐查询路径错误')
                    packet['assets'][name]=hashlib.sha256((path.parent/name).read_bytes()).hexdigest()
    raw=json.dumps(packet,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    ready=Path(folder)/'ready'
    ready.mkdir(parents=True,exist_ok=True)
    file=ready/(hashlib.sha256(raw).hexdigest()+'.ready.json')
    if not file.exists():
        temp=ready/(uuid.uuid4().hex+'.part')
        temp.write_bytes(raw)
        os.replace(temp,file)
    return file

