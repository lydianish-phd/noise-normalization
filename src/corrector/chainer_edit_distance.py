import pdb
import torch
from  torch.utils.dlpack import to_dlpack, from_dlpack
import numpy as np
from chainer import cuda
import cupy
import pytorch_pfn_extras as ppe

# Cupy kernels
_forward_kernel = cuda.elementwise(
    'raw T x1, raw T x2, raw Z l1, raw z l2, Z max_l, Z n_symbol, T unclipped_temp',
    'raw T alpha, raw T beta',
    """
        T temp = min(unclipped_temp, float(102/(2 * max_l)));
        int upper_exp = 88;
        int lower_exp = 102;
        float upper_bound = -temp + upper_exp;
        float upper_bound_2 = -2 * temp + upper_exp;
        float lower_bound = -temp - lower_exp;
        float lower_bound_2 = -2 * temp - lower_exp;
        float rescaling_factor;
        int index;
        int offset = i * (max_l + 1) * (max_l + 1);
        float exp_1t = exp(-temp);
        float exp_2t = exp(-2 * temp);
        beta[offset] = 1;
        alpha[offset] = 0;
        for(int j = 1; j < l1[i] + 1; j++){
            index = offset + j * (max_l + 1);
            beta[index] = beta[offset + (j - 1) * (max_l + 1)] * exp_1t;
            alpha[index] = j * beta[offset + j * (max_l + 1)];

            /* rescale alpha and beta */
            /*if (log(beta[index]) < lower_bound || log(beta[index]) > upper_bound){
                if (log(beta[index]) < lower_bound) {
                    rescaling_factor = exp((j+1) * temp - lower_exp + 1);
                }
                else if (log(beta[index]) > upper_bound){
                    rescaling_factor = exp((-j+1) * temp + upper_exp + -1);
                }

                for(int j_prime = 1; j_prime < j + 1; j_prime++){
                    beta[offset + j_prime * (max_l + 1)] *= rescaling_factor;
                    alpha[offset + j_prime * (max_l + 1)] *= rescaling_factor;
                }
            }*/
        }

        for(int k = 1; k < l2[i] + 1; k++){
            index = offset + k;
            beta[index] = beta[offset + k - 1] * exp_1t;
            alpha[index] = k * beta[offset + k];

            /* rescale alpha and beta */
            /*if (log(beta[index]) < lower_bound || log(beta[index]) > upper_bound){
                if (log(beta[index]) < lower_bound) {
                    rescaling_factor = exp((k+1) * temp - lower_exp + 1);
                }
                else if (log(beta[index]) > upper_bound){
                    rescaling_factor = exp((-k+1) * temp + upper_exp + -1);
                }

                for(int j_prime = 1; j_prime < l1[i] + 1; j_prime++){
                    beta[offset + j_prime * (max_l + 1)] *= rescaling_factor;
                    alpha[offset + j_prime * (max_l + 1)] *= rescaling_factor;
                }
                
                for(int k_prime = 1; k_prime < k + 1; k_prime++){
                    beta[offset + k_prime] *= rescaling_factor;
                    alpha[offset + k_prime] *= rescaling_factor;
                }
            }*/
        }

        for(int j = 1; j < l1[i] + 1; j++){
            for(int k = 1; k < l2[i] + 1; k++){
                index = offset + j * (max_l + 1) + k;
                T C = 0;
                int offset1 = i * max_l * n_symbol + j - 1;
                int offset2 = i * max_l * n_symbol + k - 1;
                for(int r = 0; r < n_symbol; r++)
                    C += abs(x1[offset1 + r * max_l] - x2[offset2 + r * max_l]) * 0.5;
                T expC = exp(-C * temp);
                T S = beta[index - (max_l + 1)] + beta[index - 1];
                alpha[index] = (alpha[index - max_l - 2] + beta[index - max_l - 2] * C) * expC +
                                (S + alpha[index - max_l - 1] + alpha[index - 1]) * exp_1t - 
                                (alpha[index - max_l - 2] + beta[index - max_l - 2] * 2) * exp_2t;
                beta[index] = beta[index - max_l - 2] * (expC - exp_2t) + exp_1t * S;
                
                /* rescale alpha and beta */
                /*if (log(beta[index]) < lower_bound_2 || log(beta[index]) > upper_bound_2){
                    if (log(beta[index]) < lower_bound_2) {
                        rescaling_factor = exp((k+j+2) * temp - lower_exp + 1);
                    }
                    else if (log(beta[index]) > upper_bound_2){
                        rescaling_factor = exp((-k-j+2) * temp + upper_exp + -1);
                    }

                    for(int j_prime = 1; j_prime < l1[i] + 1; j_prime++){
                        beta[offset + j_prime * (max_l + 1)] *= rescaling_factor;
                        alpha[offset + j_prime * (max_l + 1)] *= rescaling_factor;
                    }
                    
                    for(int k_prime = 1; k_prime < l2[i] + 1; k_prime++){
                        beta[offset + k_prime] *= rescaling_factor;
                        alpha[offset + k_prime] *= rescaling_factor;
                    }
                    
                    for(int j_prime = 1; j_prime < j + 1; j_prime++){
                        for(int k_prime = 1; k_prime < k + 1; k_prime++){
                            beta[offset + j_prime * (max_l + 1) + k_prime] *= rescaling_factor;
                            alpha[offset + j_prime * (max_l + 1) + k_prime] *= rescaling_factor;
                        }
                    }
                }*/
            }  
        }
    """,
    name='forward_edit_dist_kernel'
)

_diff_x2_kernel = cuda.elementwise(
    'raw T x1, raw T x2, raw Z l1, raw z l2, Z max_l, Z n_symbol',
    'L dCdX',
    """
        int i0 = i / (max_l * max_l * n_symbol);
        int i1 = (i % (max_l * max_l * n_symbol)) / (max_l * max_l);
        int i2 = (i % (max_l * max_l)) / max_l;
        int i3 = i % max_l;

        if(i2 < l1[i0])
            if(i3 < l2[i0])
                if(x1[i0 * max_l * n_symbol + i1 * max_l + i2] > x2[i0 * max_l * n_symbol + i1 * max_l + i3])
                    dCdX = - 0.5;
                else
                    dCdX = 0.5;
    """,
    name='diff_x2_kernel'
)

_backward_kernel = cuda.elementwise(
    'raw T x1, raw T x2, raw L dCdX, raw T alpha, raw T beta, raw Z l1, raw Z l2, Z max_l, Z n_symbol, T temp',
    'raw T dX, raw T dAlpha, raw T dBeta',
    """

        float gap = exp(- temp);
        float exp_2t = exp(- 2 * temp);

        int i0 = i / (max_l * n_symbol);
        int m = (i % (max_l * n_symbol)) / max_l;
        int k = i % max_l;

        int offset_d = i0 * (max_l + 1) * max_l * n_symbol * 2 + m * max_l + k;
        int offset = i0 * (max_l + 1) * (max_l + 1);
        int offset_dCdX = i0 * max_l * max_l * n_symbol + m * max_l * max_l + k;

        if(k < l2[i0]){
            for(int i1 = 1; i1 < l1[i0] + 1; i1++){
                T C = 0;
                int offset1 = i0 * max_l * n_symbol + i1 - 1;
                int offset2 = i0 * max_l * n_symbol + k;
                for(int r = 0; r < n_symbol; r++)
                    C += abs(x1[offset1 + r * max_l] - x2[offset2 + r * max_l]) * 0.5;
                T expC = exp(-C * temp);

                T b_up = dBeta[offset_d + (i1 - 1) * (2 * max_l * n_symbol)];
                T a_up = dAlpha[offset_d + (i1 - 1) * (2 * max_l * n_symbol)];

                dBeta[offset_d + i1 * (2 * max_l * n_symbol)] = b_up * gap
                 - temp * beta[offset + (i1 - 1) * (max_l + 1) + k] * dCdX[offset_dCdX + (i1 - 1) * max_l] * expC;
                dAlpha[offset_d + i1 * (2 * max_l * n_symbol)] = (b_up + a_up) * gap
                 + dCdX[offset_dCdX + (i1 - 1) * max_l] * expC * (
                     - temp * (beta[offset + (i1 - 1) * (max_l + 1) + k] * C +
                      alpha[offset + (i1 - 1) * (max_l + 1) + k]) + beta[offset + (i1 - 1) * (max_l + 1) + k]);

            }

            for(int j = k; j < l2[i0] - 1; j++){
                for(int i1 = 1; i1 < l1[i0] + 1; i1++){
                    T C = 0;
                    int offset1 = i0 * max_l * n_symbol + i1 - 1;
                    int offset2 = i0 * max_l * n_symbol + j + 1;
                    for(int r = 0; r < n_symbol; r++)
                        C += abs(x1[offset1 + r * max_l] - x2[offset2 + r * max_l]) * 0.5;
                    T expC = exp(-C * temp);

                    int index0 = offset_d + i1 * (2 * max_l * n_symbol) + n_symbol * max_l;
                    T b_up = dBeta[offset_d + (i1 - 1) * (2 * max_l * n_symbol) + n_symbol * max_l];
                    T b_left = dBeta[offset_d + i1 * (2 * max_l * n_symbol)];
                    T b_d = dBeta[offset_d + (i1 - 1) * (2 * max_l * n_symbol)];

                    T a_up = dAlpha[offset_d + (i1 - 1) * (2 * max_l * n_symbol) + n_symbol * max_l];

                    dBeta[index0] = b_d * (expC - exp_2t) + (b_left + b_up) * gap;        
                    dAlpha[index0] = (b_d * C + dAlpha[offset_d + (i1 - 1) * (2 * max_l * n_symbol)]) * expC + 
                        (b_left + b_up + dAlpha[offset_d + i1 * (2 * max_l * n_symbol)] + a_up) * gap - 
                        (dAlpha[offset_d + (i1 - 1) * (2 * max_l * n_symbol)] + 2 * dBeta[offset_d + (i1 - 1)
                         * (2 * max_l * n_symbol)]) * exp_2t;

                    dBeta[offset_d + (i1 - 1) * (2 * max_l * n_symbol)] = b_up;
                    dAlpha[offset_d + (i1 - 1) * (2 * max_l * n_symbol)] = a_up;
                }

                dBeta[offset_d + l1[i0] * (2 * max_l * n_symbol)] =
                    dBeta[offset_d + l1[i0] * (2 * max_l * n_symbol) + n_symbol * max_l];
                dAlpha[offset_d + l1[i0] * (2 * max_l * n_symbol)] =
                    dAlpha[offset_d + l1[i0] * (2 * max_l * n_symbol) + n_symbol * max_l];
            }
            if(k < l2[i0] - 1){
                T last_dB = dBeta[offset_d + l1[i0] * (2 * max_l * n_symbol) + n_symbol * max_l];
                T last_dA = dAlpha[offset_d + l1[i0] * (2 * max_l * n_symbol) + n_symbol * max_l];
                T last_B = beta[offset + l1[i0] * (max_l + 1) + l2[i0]];
                T last_A = alpha[offset + l1[i0] * (max_l + 1) + l2[i0]];
                dX[i] = (last_dA * last_B - last_A * last_dB) / (last_B * last_B);
            }
            else{
                T last_dB = dBeta[offset_d + l1[i0] * (2 * max_l * n_symbol)];
                T last_dA = dAlpha[offset_d + l1[i0] * (2 * max_l * n_symbol)];
                T last_B = beta[offset + l1[i0] * (max_l + 1) + l2[i0]];
                T last_A = alpha[offset + l1[i0] * (max_l + 1) + l2[i0]];
                dX[i] = (last_dA * last_B - last_A * last_dB) / (last_B * last_B);
            }
        }
    """,
    name='backward_edit_dist_kernel'
)

# Autograd Function class

class EditDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, outputs, tokenizer, temp=4, ignore_token_label=-100):
        torch_x1, torch_x2 = one_hot_encoding(inputs, outputs, tokenizer, ignore_token_label)
                
        ctx.inputs = inputs
        ctx.torch_x1 = torch_x1
        ctx.torch_x2 = torch_x2
        ctx.temp = temp

        x1 = cupy.ascontiguousarray(cupy.fromDlpack(to_dlpack(torch_x1.detach())))
        x2 = cupy.ascontiguousarray(cupy.fromDlpack(to_dlpack(torch_x2.detach())))

        l1 = cupy.sum((cupy.sum(x1, axis=1) > 0).astype(np.int32), axis=1)
        l2 = cupy.sum((cupy.sum(x2, axis=1) > 0).astype(np.int32), axis=1)
        alpha = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        beta = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        _forward_kernel(x1, x2, l1, l2, x1.shape[2], x1.shape[1], temp, alpha, beta, size=len(x1))
        alpha = alpha[list(range(len(l1))), l1, l2]
        beta = beta[list(range(len(l1))), l1, l2]
        d = alpha / beta

        alpha = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        beta = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        _forward_kernel(x1, x1, l1, l1, x1.shape[2], x1.shape[1], temp, alpha, beta, size=len(x1))
        alpha = alpha[list(range(len(l1))), l1, l1]
        beta = beta[list(range(len(l1))), l1, l1]
        d11 = alpha / beta

        alpha = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        beta = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        _forward_kernel(x2, x2, l2, l2, x1.shape[2], x1.shape[1], temp, alpha, beta, size=len(x1))
        alpha = alpha[list(range(len(l1))), l2, l2]
        beta = beta[list(range(len(l1))), l2, l2]
        d22 = alpha / beta
        res = d - 0.5 * (d11 + d22)
        torch_res = from_dlpack(res.toDlpack())
        ctx.save_for_backward(torch_res)
        return torch_res

    @staticmethod
    def backward(ctx, grad_output):
        print("...........SED backward function called...........")
        torch_x1 = ctx.torch_x1
        torch_x2 = ctx.torch_x2
        temp = ctx.temp
        torch_g, _ = grad_output

        x1 = cupy.fromDlpack(to_dlpack(torch_x1.detach())).ravel()
        x2 = cupy.fromDlpack(to_dlpack(torch_x2.detach())).ravel()
        dX = cupy.zeros(x2.shape, dtype=np.float32)
        g = cupy.fromDlpack(to_dlpack(torch_g.detach())).ravel()

        l1 = cupy.sum((cupy.sum(x1, axis=1) > 0).astype(np.int32), axis=1)
        l2 = cupy.sum((cupy.sum(x2, axis=1) > 0).astype(np.int32), axis=1)
        alpha = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        beta = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        _forward_kernel(x1, x2, l1, l2, x1.shape[2], x1.shape[1], temp, alpha, beta, size=len(x1))

        dCdX = cupy.zeros((x1.shape[0], x1.shape[1], x1.shape[2], x2.shape[2]), dtype=np.float32)
        _diff_x2_kernel(x1, x2, l1, l2, x1.shape[2], x1.shape[1], dCdX)

        dA = cupy.zeros((x1.shape[0], x1.shape[2] + 1, 2, x1.shape[1], x1.shape[2]), dtype=np.float32)
        dB = cupy.zeros((x1.shape[0], x1.shape[2] + 1, 2, x1.shape[1], x1.shape[2]), dtype=np.float32)

        _backward_kernel(x1, x2, dCdX, alpha, beta, l1, l2, x1.shape[2], x1.shape[1], temp, dX, dA, dB,
                         size=dX.size)

        dCdX = cupy.zeros((x1.shape[0], x1.shape[1], x2.shape[2], x2.shape[2]), dtype=np.float32)
        _diff_x2_kernel(x2, x2, l2, l2, x1.shape[2], x1.shape[1], dCdX)
        dCdX[:, :, np.arange(x2.shape[2]), np.arange(x2.shape[2])] = 0
        alpha = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        beta = cupy.zeros((x1.shape[0], x1.shape[2] + 1, x1.shape[2] + 1), dtype=np.float32)
        _forward_kernel(x2, x2, l2, l2, x1.shape[2], x1.shape[1], temp, alpha, beta, size=len(x2))

        dA = cupy.zeros((x1.shape[0], x1.shape[2] + 1, 2, x1.shape[1], x1.shape[2]), dtype=np.float32)
        dB = cupy.zeros((x1.shape[0], x1.shape[2] + 1, 2, x1.shape[1], x1.shape[2]), dtype=np.float32)

        dX2 = cupy.zeros(x2.shape, dtype=np.float32)
        _backward_kernel(x2, x2, dCdX, alpha, beta, l2, l2, x1.shape[2], x1.shape[1], temp, dX2, dA, dB,
                         size=dX2.size)
        dX = dX - 0.5 * dX2

        dX = dX.T * g
        grad_input = dX.T
        torch_grad_input = from_dlpack(grad_input.toDlpack())
        return torch_grad_input, None

# Helper functions

def _one_hot_encoding(X, alphabet_dict, max_seq_length, smooth=1.):
    out = np.zeros((len(X), len(alphabet_dict), max_seq_length), dtype=np.float32)
    if smooth < 1:
        out[:] = (1 - smooth) / (len(alphabet_dict) - 1)
    for i, seq in enumerate(X):
        l = len(seq)
        for j, c in enumerate(seq):
            out[i, alphabet_dict[c], j] = smooth
        out[i, :, l:] = 0
    #pdb.set_trace()
    return out

def _soft_edit_distance(prediction, target, temp=4):
    '''
    temp is the temperature
    temp = |tau| in the formula, where tau < 0.
    when temp = 4, R2 coeff between soft edit distance and classic edit distance is 0.9999
    (significant for p < 0.01)
    '''
    max_length = max(len(target), len(prediction))
    alphabet = set(prediction + target)
    alphabet_dict = dict(zip(alphabet, range(len(alphabet))))
    target_enc = torch.from_numpy(_one_hot_encoding([target], alphabet_dict, max_length)).cuda()
    output_enc = torch.from_numpy(_one_hot_encoding([prediction], alphabet_dict, max_length)).cuda()
    return EditDistance.apply((target_enc, output_enc, target, prediction), temp)

# Main functions
def one_hot_encoding(inputs, outputs, tokenizer, ignore_token_label):
    labels = inputs["labels"]
    logits = outputs["logits"]
    # select masked tokens
    mask = labels != ignore_token_label
    try:
        labels = labels[mask]
    except:
        print("an error occurred")
        #pdb.set_trace()
    preds = logits.argmax(dim=-1)
    preds = preds[mask]
    # detokenize preds and labels
    if labels.nelement() != 0:
        target = tokenizer.batch_decode(labels, skip_special_tokens=True) 
    else:
        target = [""]
    if preds.nelement() != 0:
        prediction = tokenizer.batch_decode(preds, skip_special_tokens=True) 
    else:
        prediction = [""]
    # one-hot encoding
    max_length = max(max([len(x) for x in target]), max([len(x) for x in prediction]))
    alphabet = set(''.join(prediction) + ''.join(target))
    alphabet_dict = dict(zip(alphabet, range(len(alphabet))))
    torch_x1 = torch.from_numpy(_one_hot_encoding(target, alphabet_dict, max_length)).cuda()
    torch_x2 = torch.from_numpy(_one_hot_encoding(prediction, alphabet_dict, max_length)).cuda()
    return torch_x1, torch_x2


def soft_edit_distance(predictions, targets, temp=4):
    if not predictions or not targets:
        return torch.Tensor([0]).mean().cuda()
    return torch.Tensor([ _soft_edit_distance(pred, target, temp) for (pred, target) in zip(predictions, targets) ]).mean().cuda()