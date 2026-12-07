# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""``python -m twin_odometer`` runs the experiment."""

import sys

from .experiment import main

sys.exit(main())
