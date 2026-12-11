/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/math.h"
#include "common/opencl.h"
#include "control/control.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_gui.h"
#include "develop/imageop_math.h"
#include "gui/accelerators.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/iop_api.h"

#include <glib.h>
#include <math.h>
#include <stdlib.h>

/** DOCUMENTATION
 *
 * CMY density: film-scanner style colour and tone controls.
 *
 * Every RGB channel of the (linear, scene-referred) working space is read as
 * the transmittance of a dye layer and turned into an optical density:
 *
 *   C = -log10(R)   M = -log10(G)   Y = -log10(B)
 *
 * In density space:
 *  - adding a constant to one layer is a colour filtration (like the CC
 *    filters or the C/M/Y balance of a film scanner),
 *  - adding a constant to all layers is a print/scan exposure change
 *    (+0.30 D = one stop darker),
 *  - scaling the distance from a pivot density is a gamma / paper grade
 *    change (pivoting on middle grey by default),
 *  - a soft toe and shoulder per layer bend highlights and shadows
 *    independently, like the characteristic curve of a film layer.
 *
 * The result is converted back with RGB = 10^-D. Nothing is clipped: values
 * above 1 (negative densities) pass through, and values <= 0 keep their
 * residual so out-of-gamut / negative data are not destroyed.
 **/

#define CMYD_EPS 1e-6f                      // transmittance floor, D max = 6
#define CMYD_LOG2_10 3.32192809488736234787f // log2(10)

DT_MODULE_INTROSPECTION(1, dt_iop_cmydensity_params_t)

typedef struct dt_iop_cmydensity_params_t
{
  float density;     // $MIN: -2.0 $MAX: 2.0 $DEFAULT: 0.0 $DESCRIPTION: "density"
  float contrast;    // $MIN: 0.1 $MAX: 4.0 $DEFAULT: 1.0 $DESCRIPTION: "contrast"
  float pivot;       // $MIN: 0.001 $MAX: 1.0 $DEFAULT: 0.18 $DESCRIPTION: "pivot (middle grey)"
  float offset_c;    // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "cyan"
  float offset_m;    // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "magenta"
  float offset_y;    // $MIN: -1.0 $MAX: 1.0 $DEFAULT: 0.0 $DESCRIPTION: "yellow"
  float contrast_c;  // $MIN: 0.25 $MAX: 4.0 $DEFAULT: 1.0 $DESCRIPTION: "cyan"
  float contrast_m;  // $MIN: 0.25 $MAX: 4.0 $DEFAULT: 1.0 $DESCRIPTION: "magenta"
  float contrast_y;  // $MIN: 0.25 $MAX: 4.0 $DEFAULT: 1.0 $DESCRIPTION: "yellow"
  float shoulder_c;  // $MIN: -0.9 $MAX: 0.9 $DEFAULT: 0.0 $DESCRIPTION: "cyan shadows"
  float shoulder_m;  // $MIN: -0.9 $MAX: 0.9 $DEFAULT: 0.0 $DESCRIPTION: "magenta shadows"
  float shoulder_y;  // $MIN: -0.9 $MAX: 0.9 $DEFAULT: 0.0 $DESCRIPTION: "yellow shadows"
  float toe_c;       // $MIN: -0.9 $MAX: 0.9 $DEFAULT: 0.0 $DESCRIPTION: "cyan highlights"
  float toe_m;       // $MIN: -0.9 $MAX: 0.9 $DEFAULT: 0.0 $DESCRIPTION: "magenta highlights"
  float toe_y;       // $MIN: -0.9 $MAX: 0.9 $DEFAULT: 0.0 $DESCRIPTION: "yellow highlights"
} dt_iop_cmydensity_params_t;

typedef struct dt_iop_cmydensity_gui_data_t
{
  GtkNotebook *notebook;
  GtkWidget *density, *contrast, *pivot;
  GtkWidget *offset_c, *offset_m, *offset_y;
  GtkWidget *contrast_c, *contrast_m, *contrast_y;
  GtkWidget *shoulder_c, *shoulder_m, *shoulder_y;
  GtkWidget *toe_c, *toe_m, *toe_y;
} dt_iop_cmydensity_gui_data_t;

typedef struct dt_iop_cmydensity_data_t
{
  dt_aligned_pixel_t gain;     // per-layer contrast * master contrast
  dt_aligned_pixel_t offset;   // pivot density + per-layer offset + master density
  dt_aligned_pixel_t shoulder; // shadows (denser than pivot)
  dt_aligned_pixel_t toe;      // highlights (thinner than pivot)
  float pivot_density;
} dt_iop_cmydensity_data_t;

typedef struct dt_iop_cmydensity_global_data_t
{
  int kernel_cmydensity;
} dt_iop_cmydensity_global_data_t;


const char *name()
{
  return _("CMY density");
}

const char *aliases()
{
  return _("film|scanner|density|filtration|cyan|magenta|yellow|dye");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description(self,
                                _("film-scanner style colour and tone controls on\n"
                                  "cyan, magenta and yellow dye densities"),
                                _("corrective and creative"),
                                _("linear, RGB, scene-referred"),
                                _("non-linear, RGB, density"),
                                _("linear, RGB, scene-referred"));
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING | IOP_FLAGS_ALLOW_TILING;
}

int default_group()
{
  return IOP_GROUP_COLOR | IOP_GROUP_GRADING;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  const dt_iop_cmydensity_params_t *const p = (dt_iop_cmydensity_params_t *)p1;
  dt_iop_cmydensity_data_t *const d = piece->data;

  const float pivot_density = -log10f(MAX(p->pivot, CMYD_EPS));
  d->pivot_density = pivot_density;

  const float off[3] = { p->offset_c, p->offset_m, p->offset_y };
  const float con[3] = { p->contrast_c, p->contrast_m, p->contrast_y };
  const float sh[3] = { p->shoulder_c, p->shoulder_m, p->shoulder_y };
  const float toe[3] = { p->toe_c, p->toe_m, p->toe_y };

  for(int c = 0; c < 3; c++)
  {
    d->gain[c] = con[c] * p->contrast;
    d->offset[c] = pivot_density + off[c] + p->density;
    d->shoulder[c] = sh[c];
    d->toe[c] = toe[c];
  }
  d->gain[3] = 1.0f;
  d->offset[3] = pivot_density;
  d->shoulder[3] = 0.0f;
  d->toe[3] = 0.0f;

  // a neutral module does nothing: skip it in the pipe
  const gboolean identity = p->density == 0.0f && p->contrast == 1.0f
    && off[0] == 0.0f && off[1] == 0.0f && off[2] == 0.0f
    && con[0] == 1.0f && con[1] == 1.0f && con[2] == 1.0f
    && sh[0] == 0.0f && sh[1] == 0.0f && sh[2] == 0.0f
    && toe[0] == 0.0f && toe[1] == 0.0f && toe[2] == 0.0f;
  if(identity) piece->enabled = FALSE;
}

// monotonic soft toe / shoulder around the pivot.
// u > 0 : denser than the pivot (shadows), u < 0 : thinner (highlights).
// for k in (-1, 1) the slope stays > 0, so tones never reverse.
static inline float _toe_shoulder(const float u, const float toe, const float shoulder)
{
  const float pos = MAX(u, 0.0f);
  const float neg = MAX(-u, 0.0f);
  const float pos_out = pos * (1.0f + shoulder * pos / (1.0f + pos));
  const float neg_out = neg * (1.0f + toe * neg / (1.0f + neg));
  return pos_out - neg_out;
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const ivoid,
             void *const ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  if(!dt_iop_have_required_input_format(4 /*we need full-color pixels*/, self, piece->colors,
                                        ivoid, ovoid, roi_in, roi_out))
    return;

  const dt_iop_cmydensity_data_t *const d = piece->data;
  const float *const restrict in = (const float *)ivoid;
  float *const restrict out = (float *)ovoid;
  const size_t npixels = (size_t)roi_out->width * roi_out->height;

  const float *const restrict gain = DT_IS_ALIGNED_PIXEL(d->gain);
  const float *const restrict offset = DT_IS_ALIGNED_PIXEL(d->offset);
  const float *const restrict shoulder = DT_IS_ALIGNED_PIXEL(d->shoulder);
  const float *const restrict toe = DT_IS_ALIGNED_PIXEL(d->toe);
  const float pivot_density = d->pivot_density;

  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
  {
    const float *const restrict pix_in = in + 4 * k;
    float *const restrict pix_out = out + 4 * k;

    for(int c = 0; c < 3; c++)
    {
      const float x = pix_in[c];
      const float xc = MAX(x, CMYD_EPS);
      // transmittance -> density: D = -log10(x)
      const float D = -log2f(xc) / CMYD_LOG2_10;
      const float u = _toe_shoulder((D - pivot_density) * gain[c], toe[c], shoulder[c]);
      const float Dout = offset[c] + u;
      // density -> transmittance: x = 10^-D, plus the residual below the floor
      pix_out[c] = exp2f(-Dout * CMYD_LOG2_10) + (x - xc);
    }
    pix_out[3] = pix_in[3];
  }
}

#ifdef HAVE_OPENCL
int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_cmydensity_data_t *const d = piece->data;
  const dt_iop_cmydensity_global_data_t *const gd = self->global_data;

  const int devid = piece->pipe->devid;
  const int width = roi_in->width;
  const int height = roi_in->height;

  return dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_cmydensity, width, height,
                                          CLARG(dev_in), CLARG(dev_out), CLARG(width), CLARG(height),
                                          CLARG(d->gain), CLARG(d->offset), CLARG(d->shoulder),
                                          CLARG(d->toe), CLARG(d->pivot_density));
}
#endif

void init_global(dt_iop_module_so_t *self)
{
  dt_iop_cmydensity_global_data_t *gd = malloc(sizeof(dt_iop_cmydensity_global_data_t));
  self->data = gd;
  const int program = 54; // cmydensity.cl, from programs.conf
  gd->kernel_cmydensity = dt_opencl_create_kernel(program, "cmydensity");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  dt_iop_cmydensity_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_cmydensity);
  free(self->data);
  self->data = NULL;
}

void init_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = dt_calloc1_align_type(dt_iop_cmydensity_data_t);
}

void cleanup_pipe(dt_iop_module_t *self, dt_dev_pixelpipe_t *pipe, dt_dev_pixelpipe_iop_t *piece)
{
  dt_free_align(piece->data);
  piece->data = NULL;
}

void init_presets(dt_iop_module_so_t *self)
{
  dt_iop_cmydensity_params_t p = (dt_iop_cmydensity_params_t){
    .density = 0.0f, .contrast = 1.0f, .pivot = 0.18f,
    .offset_c = 0.0f, .offset_m = 0.0f, .offset_y = 0.0f,
    .contrast_c = 1.0f, .contrast_m = 1.0f, .contrast_y = 1.0f,
    .shoulder_c = 0.0f, .shoulder_m = 0.0f, .shoulder_y = 0.0f,
    .toe_c = 0.0f, .toe_m = 0.0f, .toe_y = 0.0f };

  // warm minilab-style scan: less cyan, more yellow, a touch more contrast
  p.offset_c = -0.03f;
  p.offset_y = 0.04f;
  p.contrast = 1.1f;
  dt_gui_presets_add_generic(_("warm scan"), self->op, self->version(), &p, sizeof(p), 1,
                             DEVELOP_BLEND_CS_RGB_SCENE);

  // cool scan
  p.offset_c = 0.03f;
  p.offset_y = -0.04f;
  p.contrast = 1.0f;
  dt_gui_presets_add_generic(_("cool scan"), self->op, self->version(), &p, sizeof(p), 1,
                             DEVELOP_BLEND_CS_RGB_SCENE);

  // dense print with deep shadows
  p.offset_c = p.offset_y = 0.0f;
  p.density = 0.08f;
  p.contrast = 1.25f;
  p.shoulder_c = p.shoulder_m = p.shoulder_y = 0.3f;
  dt_gui_presets_add_generic(_("dense print"), self->op, self->version(), &p, sizeof(p), 1,
                             DEVELOP_BLEND_CS_RGB_SCENE);
}

static void _set_layer_colors(GtkWidget *w, const int layer)
{
  // left = less dye (more light of that channel), right = more dye
  static const float light[3][3] = { { 1.0f, 0.5f, 0.5f }, { 0.5f, 1.0f, 0.5f }, { 0.5f, 0.5f, 1.0f } };
  static const float dye[3][3] = { { 0.3f, 0.9f, 0.9f }, { 0.9f, 0.3f, 0.9f }, { 0.9f, 0.9f, 0.3f } };
  dt_bauhaus_slider_set_stop(w, 0.0f, light[layer][0], light[layer][1], light[layer][2]);
  dt_bauhaus_slider_set_stop(w, 0.5f, 0.75f, 0.75f, 0.75f);
  dt_bauhaus_slider_set_stop(w, 1.0f, dye[layer][0], dye[layer][1], dye[layer][2]);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_cmydensity_gui_data_t *g = IOP_GUI_ALLOC(cmydensity);
  dt_iop_module_t *sect = NULL;

  static dt_action_def_t notebook_def = { };
  g->notebook = dt_ui_notebook_new(&notebook_def);
  dt_action_define_iop(self, NULL, N_("page"), GTK_WIDGET(g->notebook), &notebook_def);

  // --- master page
  self->widget = dt_ui_notebook_page(g->notebook, N_("master"), _("overall density and contrast"));

  g->density = dt_bauhaus_slider_from_params(self, "density");
  dt_bauhaus_slider_set_soft_range(g->density, -1.0f, 1.0f);
  dt_bauhaus_slider_set_digits(g->density, 3);
  dt_bauhaus_slider_set_format(g->density, " D");
  gtk_widget_set_tooltip_text(g->density, _("overall density (blackness) added to all three dye layers.\n"
                                            "+0.30 D is one stop darker, -0.30 D one stop brighter."));

  g->contrast = dt_bauhaus_slider_from_params(self, "contrast");
  dt_bauhaus_slider_set_soft_range(g->contrast, 0.5f, 2.0f);
  dt_bauhaus_slider_set_digits(g->contrast, 3);
  gtk_widget_set_tooltip_text(g->contrast, _("density gain around the pivot, like a paper grade or film gamma"));

  g->pivot = dt_bauhaus_slider_from_params(self, "pivot");
  dt_bauhaus_slider_set_soft_range(g->pivot, 0.05f, 0.5f);
  dt_bauhaus_slider_set_digits(g->pivot, 2);
  dt_bauhaus_slider_set_factor(g->pivot, 100.0f);
  dt_bauhaus_slider_set_format(g->pivot, "%");
  gtk_widget_set_tooltip_text(g->pivot, _("linear value that contrast and toe/shoulder pivot around.\n"
                                          "18% is scene-referred middle grey (D = 0.745)."));

  // --- balance page: C/M/Y filtration
  self->widget = dt_ui_notebook_page(g->notebook, N_("balance"), _("cyan / magenta / yellow filtration"));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("balance"));
  g->offset_c = dt_bauhaus_slider_from_params(sect, "offset_c");
  g->offset_m = dt_bauhaus_slider_from_params(sect, "offset_m");
  g->offset_y = dt_bauhaus_slider_from_params(sect, "offset_y");
  GtkWidget *offs[3] = { g->offset_c, g->offset_m, g->offset_y };
  for(int i = 0; i < 3; i++)
  {
    dt_bauhaus_slider_set_soft_range(offs[i], -0.25f, 0.25f);
    dt_bauhaus_slider_set_digits(offs[i], 3);
    dt_bauhaus_slider_set_format(offs[i], " D");
    _set_layer_colors(offs[i], i);
  }
  gtk_widget_set_tooltip_text(g->offset_c, _("add (+) or remove (-) cyan density, i.e. remove or add red light"));
  gtk_widget_set_tooltip_text(g->offset_m, _("add (+) or remove (-) magenta density, i.e. remove or add green light"));
  gtk_widget_set_tooltip_text(g->offset_y, _("add (+) or remove (-) yellow density, i.e. remove or add blue light"));

  // --- contrast page: per-layer gamma
  self->widget = dt_ui_notebook_page(g->notebook, N_("layers"), _("per-layer contrast, toe and shoulder"));
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "layer contrast")));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("contrast"));
  g->contrast_c = dt_bauhaus_slider_from_params(sect, "contrast_c");
  g->contrast_m = dt_bauhaus_slider_from_params(sect, "contrast_m");
  g->contrast_y = dt_bauhaus_slider_from_params(sect, "contrast_y");
  GtkWidget *cons[3] = { g->contrast_c, g->contrast_m, g->contrast_y };
  for(int i = 0; i < 3; i++)
  {
    dt_bauhaus_slider_set_soft_range(cons[i], 0.5f, 2.0f);
    dt_bauhaus_slider_set_digits(cons[i], 3);
    gtk_widget_set_tooltip_text(cons[i], _("density gain of this dye layer around the pivot.\n"
                                           "crossing the layer gammas gives crossed-curve casts."));
  }

  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "shadows shoulder")));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("shoulder"));
  g->shoulder_c = dt_bauhaus_slider_from_params(sect, "shoulder_c");
  g->shoulder_m = dt_bauhaus_slider_from_params(sect, "shoulder_m");
  g->shoulder_y = dt_bauhaus_slider_from_params(sect, "shoulder_y");

  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "highlights toe")));
  sect = DT_IOP_SECTION_FOR_PARAMS(self, N_("toe"));
  g->toe_c = dt_bauhaus_slider_from_params(sect, "toe_c");
  g->toe_m = dt_bauhaus_slider_from_params(sect, "toe_m");
  g->toe_y = dt_bauhaus_slider_from_params(sect, "toe_y");

  GtkWidget *shs[3] = { g->shoulder_c, g->shoulder_m, g->shoulder_y };
  GtkWidget *toes[3] = { g->toe_c, g->toe_m, g->toe_y };
  for(int i = 0; i < 3; i++)
  {
    dt_bauhaus_slider_set_digits(shs[i], 3);
    dt_bauhaus_slider_set_digits(toes[i], 3);
    gtk_widget_set_tooltip_text(shs[i], _("+ expands density above the pivot (deeper, denser shadows in this layer)\n"
                                          "- compresses it (lifted, softer shadows)"));
    gtk_widget_set_tooltip_text(toes[i], _("+ expands density below the pivot (thinner, brighter highlights in this layer)\n"
                                           "- compresses it (softer highlight roll-off)"));
  }

  self->widget = GTK_WIDGET(g->notebook);
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
