import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from testr.adet.layers.deformable_transformer import DeformableTransformer

from testr.adet.layers.pos_encoding import PositionalEncoding1D
from testr.adet.utils.misc import NestedTensor, inverse_sigmoid_offset, nested_tensor_from_tensor_list, sigmoid_offset
from testr.adet.layers.pos_encoding import PositionalEncoding2D

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k)
                                    for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class SimpleConfidenceHead(nn.Module):
    """
    Fuse multi-scale projected features (the outputs of diff_feat_proj -> srcs)
    and predict a 1-channel confidence map in [0,1].

    Input: list[src] where each src is (B, d_model, H_i, W_i)
    Output: pred_conf (B, 1, H_out, W_out) with H_out/W_out == largest H_i/W_i (srcs[0] assumed largest)
    """
    def __init__(self, d_model, num_levels):
        super().__init__()
        self.d_model = d_model
        self.num_levels = num_levels

        # After concatenation we reduce channels and produce a 1-channel output
        in_ch = d_model * num_levels
        hidden = max(in_ch // 2, d_model)

        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1)  # logits
        )

    def forward(self, srcs):
        """
        srcs: list of tensors [(B, d_model, H1, W1), (B,d_model,H2,W2), ...]
        We upsample all to srcs[0] spatial size, concat channel-wise and predict a single-channel map.
        """
        assert len(srcs) == self.num_levels, f"Expected {self.num_levels} levels, got {len(srcs)}"

        # target spatial size -> use the largest (assume srcs[-1] is largest)
        target_h, target_w = srcs[-1].shape[-2], srcs[-1].shape[-1]
        upsampled = []
        for s in srcs:
            if s.shape[-2] != target_h or s.shape[-1] != target_w:
                s_up = F.interpolate(s, size=(target_h, target_w), mode='bilinear', align_corners=False)
            else:
                s_up = s
            upsampled.append(s_up)

        # concat along channel
        x = torch.cat(upsampled, dim=1)  # (B, d_model * num_levels, H, W)
        logits = self.fuse(x)            # (B, 1, H, W)
        probs = torch.sigmoid(logits)    # (B, 1, H, W)
        return probs, logits             # return both prob map and logits (for BCEWithLogitsLoss use logits)


class ConfidenceHead(nn.Module):
    """
    Switch between:
    simple fusion (CNN + upsampling)
    deformable transformer fusion
    """
    def __init__(self, d_model, num_levels, fusion_type="simple"):
        super().__init__()
        self.fusion_type = fusion_type

        if fusion_type == "simple":
            self.head = SimpleConfidenceHead(d_model, num_levels)
        else:
            raise ValueError(f"Unknown CONF_FUSION_TYPE {fusion_type}")

    def forward(self, srcs, masks=None, pos_embeds=None):
        if self.fusion_type == "simple":
            return self.head(srcs)  # (prob, logits)
        else:
            return self.head(srcs, masks, pos_embeds)


class TESTR(nn.Module):
    """
    Same as :class:`detectron2.modeling.ProposalNetwork`.
    Use one stage detector and a second stage for instance-wise prediction.
    """
    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)

        # fmt: off
        self.d_model                 = cfg.MODEL.TRANSFORMER.HIDDEN_DIM
        self.nhead                   = cfg.MODEL.TRANSFORMER.NHEADS
        self.num_encoder_layers      = cfg.MODEL.TRANSFORMER.ENC_LAYERS
        self.num_decoder_layers      = cfg.MODEL.TRANSFORMER.DEC_LAYERS
        self.dim_feedforward         = cfg.MODEL.TRANSFORMER.DIM_FEEDFORWARD
        self.dropout                 = cfg.MODEL.TRANSFORMER.DROPOUT
        self.activation              = "relu"
        self.return_intermediate_dec = True
        self.num_feature_levels      = cfg.MODEL.TRANSFORMER.NUM_FEATURE_LEVELS
        self.dec_n_points            = cfg.MODEL.TRANSFORMER.ENC_N_POINTS
        self.enc_n_points            = cfg.MODEL.TRANSFORMER.DEC_N_POINTS
        self.num_proposals           = cfg.MODEL.TRANSFORMER.NUM_QUERIES
        self.pos_embed_scale         = cfg.MODEL.TRANSFORMER.POSITION_EMBEDDING_SCALE
        self.num_ctrl_points         = cfg.MODEL.TRANSFORMER.NUM_CTRL_POINTS
        self.num_classes             = cfg.MODEL.TRANSFORMER.NUM_CLASSES 
        self.max_text_len            = cfg.MODEL.TRANSFORMER.NUM_CHARS
        self.voc_size                = cfg.MODEL.TRANSFORMER.VOC_SIZE
        self.sigmoid_offset          = not cfg.MODEL.TRANSFORMER.USE_POLYGON
        self.fusion_type             = cfg.MODEL.TRANSFORMER.CONF_FUSION_TYPE
        
        self.text_pos_embed   = PositionalEncoding1D(self.d_model, normalize=True, scale=self.pos_embed_scale)
        # fmt: on
        
        self.transformer = DeformableTransformer(
            d_model=self.d_model, nhead=self.nhead, num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers, dim_feedforward=self.dim_feedforward,
            dropout=self.dropout, activation=self.activation, return_intermediate_dec=self.return_intermediate_dec,
            num_feature_levels=self.num_feature_levels, dec_n_points=self.dec_n_points, 
            enc_n_points=self.enc_n_points, num_proposals=self.num_proposals,
        )
        self.ctrl_point_class = nn.Linear(self.d_model, self.num_classes)
        self.ctrl_point_coord = MLP(self.d_model, self.d_model, 2, 3)
        self.bbox_coord = MLP(self.d_model, self.d_model, 4, 3)
        self.bbox_class = nn.Linear(self.d_model, self.num_classes)
        self.text_class = nn.Linear(self.d_model, self.voc_size + 1)
        
        # Text feature-based readability classifier
        if cfg.MODEL.TRANSFORMER.ENABLE_TEXT_READABILITY:
            self.text_readability_class = nn.Linear(self.d_model, cfg.MODEL.TRANSFORMER.NUM_TEXT_READABILITY_CLASSES)

        # shared prior between instances (objects)
        self.ctrl_point_embed = nn.Embedding(self.num_ctrl_points, self.d_model)
        self.text_embed = nn.Embedding(self.max_text_len, self.d_model)

        num_channels = [1280, 1280, 640, 320]
        self.diff_feat_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_channels[i], self.d_model, kernel_size=1),     # 1x1 projection
                nn.GroupNorm(32, self.d_model),
                nn.GELU(),

                nn.Conv2d(self.d_model, self.d_model, kernel_size=3, padding=1),  # 3x3 conv
                nn.GroupNorm(32, self.d_model), 
                nn.GELU(),
            )
            for i in range(len(num_channels))
        ])
        # Conditionally create confidence head
        if cfg.MODEL.TRANSFORMER.ENABLE_CONFIDENCE_HEAD:
            self.confidence_head = ConfidenceHead(
                d_model = self.d_model,
                num_levels=len(self.diff_feat_proj),
                fusion_type=self.fusion_type
            )
        else:
            self.confidence_head = None
        
        
        self.aux_loss = cfg.MODEL.TRANSFORMER.AUX_LOSS

        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        self.ctrl_point_class.bias.data = torch.ones(self.num_classes) * bias_value
        self.bbox_class.bias.data = torch.ones(self.num_classes) * bias_value
        
        # Initialize text readability classifier bias if enabled
        if cfg.MODEL.TRANSFORMER.ENABLE_TEXT_READABILITY:
            self.text_readability_class.bias.data = torch.ones(cfg.MODEL.TRANSFORMER.NUM_TEXT_READABILITY_CLASSES) * bias_value
        nn.init.constant_(self.ctrl_point_coord.layers[-1].weight.data, 0)
        nn.init.constant_(self.ctrl_point_coord.layers[-1].bias.data, 0)
        for proj in self.diff_feat_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        num_pred = self.num_decoder_layers
        self.ctrl_point_class = nn.ModuleList(
            [self.ctrl_point_class for _ in range(num_pred)])
        self.ctrl_point_coord = nn.ModuleList(
            [self.ctrl_point_coord for _ in range(num_pred)])
        self.transformer.decoder.bbox_embed = None

        nn.init.constant_(self.bbox_coord.layers[-1].bias.data[2:], 0.0)
        self.transformer.bbox_class_embed = self.bbox_class
        self.transformer.bbox_embed = self.bbox_coord

        self.to(self.device)
        self.pos_enc_2d= PositionalEncoding2D(128, normalize=True)


    def forward(self, samples):
        
        extracted_feats = samples
        pos = [self.pos_enc_2d(x) for x in extracted_feats]
        
        srcs = []
        masks = []
        for l, feat in enumerate(extracted_feats):
            b, _, feat_H, feat_W = feat.shape
            srcs.append(self.diff_feat_proj[l](feat))
            masks.append(torch.zeros(b, feat_H, feat_W).to(bool).to(feat.device))

        # Conditionally compute confidence predictions
        if self.confidence_head is not None:
            pred_conf_prob, pred_conf_logits = self.confidence_head(srcs, masks, pos)
        else:
            pred_conf_prob = None
            pred_conf_logits = None
        
        ctrl_point_embed = self.ctrl_point_embed.weight[None, ...].repeat(self.num_proposals, 1, 1)                     
        text_pos_embed = self.text_pos_embed(self.text_embed.weight)[None, ...].repeat(self.num_proposals, 1, 1)        
        text_embed = self.text_embed.weight[None, ...].repeat(self.num_proposals, 1, 1)                                 

        hs, hs_text, init_reference, inter_references, enc_outputs_class, enc_outputs_coord_unact, enc_box_ref_point = self.transformer(
            srcs, masks, pos, ctrl_point_embed, text_embed, text_pos_embed, text_mask=None)

        outputs_classes = []
        outputs_coords = []
        outputs_texts = []
        outputs_text_readability = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid_offset(reference, offset=self.sigmoid_offset)
            outputs_class = self.ctrl_point_class[lvl](hs[lvl])
            tmp = self.ctrl_point_coord[lvl](hs[lvl])
            if reference.shape[-1] == 2:
                tmp += reference[:, :, None, :]
            else:
                assert reference.shape[-1] == 4
                tmp += reference[:, :, None, :2]
            outputs_texts.append(self.text_class(hs_text[lvl]))
            
            # Text readability predictions if enabled
            if hasattr(self, 'text_readability_class'):
                # Apply classifier to each character position (Approach 2)
                text_readability_logits_per_char = self.text_readability_class(hs_text[lvl])  # (B, Q, 25, 2)
                # Aggregate across character positions to get one score per text instance
                text_readability_logits = text_readability_logits_per_char.mean(dim=2)  # (B, Q, 2)
                outputs_text_readability.append(text_readability_logits)
            
            outputs_coord = sigmoid_offset(tmp, offset=self.sigmoid_offset)
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

        outputs_class = torch.stack(outputs_classes)    
        outputs_coord = torch.stack(outputs_coords)     
        outputs_text = torch.stack(outputs_texts)       
        if hasattr(self, 'text_readability_class'):
            outputs_text_readability = torch.stack(outputs_text_readability)

        out = {'pred_logits': outputs_class[-1],        
               'pred_ctrl_points': outputs_coord[-1],   
               'pred_texts': outputs_text[-1],
               'pred_confidence': pred_conf_prob,
               'pred_confidence_logits': pred_conf_logits}
        
        # Add text readability predictions if enabled
        if hasattr(self, 'text_readability_class'):
            out['pred_text_readability'] = outputs_text_readability[-1]
            
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_class, outputs_coord, outputs_text, outputs_text_readability if hasattr(self, 'text_readability_class') else None)

        enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
        out['enc_outputs'] = {
            'pred_logits': enc_outputs_class, 'pred_boxes': enc_outputs_coord, 'pred_filtered_boxes': enc_box_ref_point}
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_text, outputs_text_readability=None):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if outputs_text_readability is not None:
            return [{'pred_logits': a, 'pred_ctrl_points': b, 'pred_texts': c, 'pred_text_readability': d}
                    for a, b, c, d in zip(outputs_class[:-1], outputs_coord[:-1], outputs_text[:-1], outputs_text_readability[:-1])]
        else:
            return [{'pred_logits': a, 'pred_ctrl_points': b, 'pred_texts': c}
                    for a, b, c in zip(outputs_class[:-1], outputs_coord[:-1], outputs_text[:-1])]
