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

#include "common.h"

#define CMYD_EPS 1e-6f

kernel void
cmydensity(read_only image2d_t in, write_only image2d_t out, int width, int height,
           const float4 gain, const float4 offset, const float4 shoulder, const float4 toe,
           const float pivot_density)
{
  const int x = get_global_id(0);
  const int y = get_global_id(1);

  if(x >= width || y >= height) return;

  const float4 i = read_imagef(in, sampleri, (int2)(x, y));

  // transmittance -> density
  const float4 xc = fmax(i, (float4)CMYD_EPS);
  const float4 D = -log10(xc);

  // contrast around the pivot, then monotonic toe / shoulder
  const float4 u = (D - (float4)pivot_density) * gain;
  const float4 pos = fmax(u, (float4)0.0f);
  const float4 neg = fmax(-u, (float4)0.0f);
  const float4 pos_out = pos * ((float4)1.0f + shoulder * pos / ((float4)1.0f + pos));
  const float4 neg_out = neg * ((float4)1.0f + toe * neg / ((float4)1.0f + neg));
  const float4 Dout = offset + pos_out - neg_out;

  // density -> transmittance, keep the residual below the floor (negatives)
  float4 o = exp10(-Dout) + (i - xc);
  o.w = i.w;

  write_imagef(out, (int2)(x, y), o);
}
