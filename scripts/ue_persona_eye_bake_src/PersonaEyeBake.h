// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Commandlets/Commandlet.h"
#include "PersonaEyeBake.generated.h"

UCLASS()
class UPersonaEyeBakeCommandlet : public UCommandlet
{
    GENERATED_BODY()

public:
    int32 Main(const FString& Params) override;
};
