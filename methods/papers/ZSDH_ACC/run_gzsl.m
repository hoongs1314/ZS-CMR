function run_gzsl(data_path, semantics_path, fold, bits, mode, output_path, numiter, seed)
% v2 固定索引入口；作者 ZSDH_ACC 求解器保持原样。
if nargin < 7, numiter = 10; end
if nargin < 8, seed = 2024; end
addpath(fullfile(fileparts(mfilename('fullpath')), 'utils'));
d = load(data_path); s = load(semantics_path);
tr = double(d.(sprintf('fold%d_train',fold))(:));
qu = double(d.(sprintf('fold%d_query',fold))(:));
ga = double(d.(sprintf('fold%d_gallery',fold))(:));
seen = double(d.(sprintf('fold%d_seen_columns',fold))(:));
unseen = double(d.(sprintf('fold%d_unseen_columns',fold))(:));
ex = double(d.(sprintf('fold%d_excluded',fold))(:));
assert(~isempty(tr) && ~isempty(qu) && ~isempty(ga));
assert(isequal(sort([tr;qu;ga;ex]),(1:size(d.labels,1))'));
assert(isempty(intersect(tr,qu)) && isempty(intersect(qu,ga)));
assert(isempty(intersect(tr,ga)) && ~any(any(d.labels(tr,unseen))));
assert(size(s.class_semantics,1)==size(d.labels,2));
fprintf('fold=%d train=%d query=%d gallery=%d\n',fold,length(tr),length(qu),length(ga));
if strcmp(mode,'check'), return; end
assert(strcmp(mode,'smoke') || strcmp(mode,'train'));
assert(~exist(output_path,'file'));
rng(seed,'twister');
if strcmp(mode,'smoke')
    tr=tr(1:320); qu=qu(1:8); ga=ga(1:64); ex=ex(1:min(8,end)); numiter=1;
end
% 核中心、RBF 尺度和中心化均值只从本折训练样本拟合。
[ix,iq,ig,ip] = kernel_views(double(d.image),tr,[qu;ex],ga);
[tx,tq,tg,tp] = kernel_views(double(d.text),tr,[qu;ex],ga);
labels = double(d.labels(tr,seen));
attrs = double(s.class_semantics(seen,:));
[W1,W2,P,t1,t2,B1,B,Z,obj] = ZSDH_ACC(ix,tx,labels,attrs,1e4,numiter,bits,1,1,1e-3,1e4,1e3,1e-5);
query_image_codes = 2*(P*Z*(W1'*iq'+t1)>0)'-1;
query_text_codes = 2*(P*Z*(W2'*tq'+t2)>0)'-1;
gallery_image_codes = 2*(P*Z*(W1'*ig'+t1)>0)'-1;
gallery_text_codes = 2*(P*Z*(W2'*tg'+t2)>0)'-1;
% 排除池只用于扩展查询 与主查询分开保存
excluded_rows = d.row_indices(ex);
excluded_image_codes = query_image_codes(length(qu)+1:end,:);
excluded_text_codes = query_text_codes(length(qu)+1:end,:);
query_image_codes = query_image_codes(1:length(qu),:);
query_text_codes = query_text_codes(1:length(qu),:);
query_rows = d.row_indices(qu); gallery_rows = d.row_indices(ga);
train_rows = d.row_indices(tr);
assert(all(isfinite(obj)) && all(isfinite(W1(:))) && all(isfinite(W2(:))));
assert(all(ismember(query_image_codes(:),[-1,1])) && size(query_image_codes,2)==bits);
save(output_path,'query_image_codes','query_text_codes','gallery_image_codes','gallery_text_codes',...
    'query_rows','gallery_rows','train_rows','excluded_rows','excluded_image_codes','excluded_text_codes',...
    'W1','W2','P','t1','t2','B','Z','obj','ip','tp','fold','bits','mode','seed','-v7');
fprintf('validated %s: query=%d gallery=%d bits=%d\n',mode,length(qu),length(ga),bits);
end

function [train,query,gallery,params] = kernel_views(features,tr,qu,ga)
mu=mean(features(tr,:),1);
x=bsxfun(@minus,features(tr,:),mu);
anchor=x(randperm(length(tr),300),:);
dist=sqdist1(x',anchor');
sigma=mean(dist(:));
assert(isfinite(sigma) && sigma>0);
k=exp(-dist/(2*sigma)); center=mean(k,1);
train=bsxfun(@minus,k,center);
query=exp(-sqdist1(bsxfun(@minus,features(qu,:),mu)',anchor')/(2*sigma));
gallery=exp(-sqdist1(bsxfun(@minus,features(ga,:),mu)',anchor')/(2*sigma));
query=bsxfun(@minus,query,center); gallery=bsxfun(@minus,gallery,center);
% 对应作者 demo 核化后的二次训练均值中心化。
residual=mean(train,1);
train=bsxfun(@minus,train,residual);
query=bsxfun(@minus,query,residual); gallery=bsxfun(@minus,gallery,residual);
params=struct('mean',mu,'anchors',anchor,'sigma',sigma,'kernel_mean',center,'residual_mean',residual);
end
