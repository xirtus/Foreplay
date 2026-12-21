#pragma once
#include "Commandlets/Commandlet.h"
#include "WardrobeProbe.generated.h"

UCLASS()
class UWardrobeProbeCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    virtual int32 Main(const FString& Params) override;
};
