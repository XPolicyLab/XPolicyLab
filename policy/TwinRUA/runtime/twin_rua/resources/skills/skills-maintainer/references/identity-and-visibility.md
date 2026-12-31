---
name: identity-and-visibility
description: Use when a correspondence is uncertain or a body disappears.
---

# Associate observations with episode instances

Propose a previous UID only when current appearance, position and motion history support the same physical body. Similar bodies in one exposure need distinct identities. A short label helps distinguish observations but can change as evidence improves.

The host compares the previous model projected into the current camera with the current SAM3 mask. Adequate overlap allows pose reuse. A projection outside the image or behind other material provides no evidence of departure. The host retains occluded instances and distinguishes repeated visible mismatches from occlusion. Omit unobserved outlines. Check newly visible material against existing instances before proposing a new identity.

Use propose_identity(ref, uid) with a previous UID from changed_instances, or null for a new instance. Keep ref local to the exposure. The host owns the persistent UID assignment.
