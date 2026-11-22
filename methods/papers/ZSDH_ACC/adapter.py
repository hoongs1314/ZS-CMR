def make_plan(a, context):
    d, out, trainout = context.d, context.out, context.trainout
    context.required += [d['global_features'] / 'dataset.mat', d['semantics'] / 'class_semantics.mat']
    commands = [context.cmd(context.spec['folder'] + '/run_gzsl_torch.py',
        '--data', d['global_features'] / 'dataset.mat', '--semantics', d['semantics'] / 'class_semantics.mat',
        '--fold', a.fold, '--bits', a.bits or 32, '--epochs', a.epochs or 10,
        '--seed', a.seed, '--device', a.device, '--mode', 'train', '--output', trainout)]
    commands.append(context.evaluator + ['-m', 'tools.runtime.evaluate_hash', '--source', str(trainout / 'codes.mat'),
        '--splits', str(d['splits']), '--dataset', a.dataset, '--fold', str(a.fold), '--method', context.method,
        '--seed', str(a.seed), '--device', a.device, '--output', str(out / 'evaluation')])
    return commands


def add_arguments(p):
    p.add_argument('--bits', type=int, choices=(8,16,32,64,128))
    p.add_argument('--epochs', type=int)
