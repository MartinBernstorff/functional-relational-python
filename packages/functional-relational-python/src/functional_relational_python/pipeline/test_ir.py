import types
from collections.abc import Mapping
from typing import Annotated

import pydantic
import pytest
from pydantic.fields import FieldInfo

from functional_relational_python.entity_graph.entity_graph import (
    FieldName,
    Optionality,
)
from functional_relational_python.entity_graph.id import Id
from functional_relational_python.pipeline import ir


class Text(pydantic.RootModel[str], frozen=True):
    pass


class CompanyId(Id[int]):
    pass


class Company(pydantic.BaseModel):
    id: CompanyId


class DepartmentId(Id[int]):
    pass


class Department(pydantic.BaseModel):
    id: DepartmentId
    company_id: CompanyId


class EmployeeId(Id[int]):
    pass


class Employee(pydantic.BaseModel):
    id: EmployeeId
    department_id: DepartmentId
    mentor_id: EmployeeId | None


def lookup(
    reference: FieldName,
    target: type[pydantic.BaseModel],
    optionality: Optionality = Optionality.REQUIRED,
) -> ir.Lookup:
    id_types: dict[type[pydantic.BaseModel], type[Id[int]]] = {
        Company: CompanyId,
        Department: DepartmentId,
        Employee: EmployeeId,
    }
    return ir.Lookup(
        reference=ir.SubjectField(field=reference),
        id_type=id_types[target],
        target=target,
        optionality=optionality,
    )


def new_model(
    name: ir.FromModelName, fields: Mapping[FieldName, ir.RuntimeAnnotation]
) -> type[pydantic.BaseModel]:
    annotations = {field.root: annotation for field, annotation in fields.items()}
    model = types.new_class(
        name.root,
        (pydantic.BaseModel,),
        {"frozen": True},
        lambda namespace: namespace.update(
            {"__module__": __name__, "__annotations__": annotations}
        ),
    )
    assert issubclass(model, pydantic.BaseModel)
    return model


def own_field(name: FieldName, annotation: ir.RuntimeAnnotation) -> ir.Field:
    model = new_model(ir.FromModelName("Model"), {name: annotation})
    match ir.Relation.of(ir.FromModel(from_model=model)).fields:
        case (ir.Field() as field,):
            return field
        case fields:
            pytest.fail(f"expected one field, got {fields}")


@pytest.mark.parametrize(
    ("annotation", "optionality"),
    [
        (Text, Optionality.REQUIRED),
        (Text | None, Optionality.OPTIONAL),
        (Text | int | None, Optionality.OPTIONAL),
        (list[Text | None], Optionality.REQUIRED),
    ],
    ids=["required", "optional", "optional union", "list of optionals"],
)
def test_a_field_is_optional_iff_its_type_admits_none(
    annotation: ir.RuntimeAnnotation, optionality: Optionality
) -> None:
    field = own_field(FieldName("name"), annotation)

    assert (field.annotation(), field.optionality()) == (annotation, optionality)


@pytest.mark.parametrize(
    ("optionality", "annotation"),
    [
        (Optionality.REQUIRED, Department),
        (Optionality.OPTIONAL, Department | None),
    ],
)
def test_a_looked_up_field_is_typed_by_the_entity_or_none(
    optionality: Optionality, annotation: ir.RuntimeAnnotation
) -> None:
    field = ir.Field.looked_up(
        FieldName("department"),
        lookup(FieldName("department_id"), Department, optionality),
        ir.NoDefault(),
    )

    assert (field.annotation(), field.optionality()) == (annotation, optionality)


def test_a_nested_field_is_as_optional_as_its_lookup() -> None:
    field = ir.NestedField(
        name=FieldName("mentor"),
        value=lookup(FieldName("mentor_id"), Employee, Optionality.OPTIONAL),
        relation=ir.Relation(
            from_model=ir.FromModelName("Employee"), fields=(), filters=()
        ),
        default=ir.NoDefault(),
        model_name=ir.DefaultModelName(),
        step=ir.CreatingStep.fake(),
    )

    assert field.optionality() == Optionality.OPTIONAL


def department_by_company() -> ir.ReverseLookup:
    return ir.ReverseLookup(
        optionality=Optionality.OPTIONAL,
        target=Department,
        via=FieldName("company_id"),
        id_type=CompanyId,
    )


def test_a_reverse_lookup_is_typed_by_the_entity_or_none() -> None:
    assert department_by_company().annotation() == Department | None


def test_a_required_reverse_lookup_is_typed_by_the_entity() -> None:
    assert department_by_company().required().annotation() == Department


def test_a_required_lookup_reads_its_reference_as_required() -> None:
    mentor = lookup(FieldName("mentor_id"), Employee, Optionality.OPTIONAL)

    assert mentor.required() == ir.Lookup(
        reference=ir.RequiredField(field=FieldName("mentor_id")),
        id_type=mentor.id_type,
        target=Employee,
        optionality=Optionality.REQUIRED,
    )


def test_lookups_are_one_per_entity_nested_included_in_first_use_order() -> None:
    department = lookup(FieldName("department_id"), Department)
    mentor = lookup(FieldName("mentor_id"), Employee, Optionality.OPTIONAL)
    company = lookup(FieldName("company_id"), Company)
    relation = ir.Relation(
        from_model=ir.FromModelName("Employee"),
        fields=(
            own_field(FieldName("id"), EmployeeId),
            ir.NestedField(
                name=FieldName("mentor"),
                value=mentor,
                relation=ir.Relation(
                    from_model=ir.FromModelName("Employee"),
                    fields=(
                        ir.NestedField(
                            name=FieldName("department"),
                            value=department,
                            relation=ir.Relation(
                                from_model=ir.FromModelName("Department"),
                                fields=(
                                    ir.Field.looked_up(
                                        FieldName("company"), company, ir.NoDefault()
                                    ),
                                ),
                                filters=(),
                            ),
                            default=ir.NoDefault(),
                            model_name=ir.DefaultModelName(),
                            step=ir.CreatingStep.fake(),
                        ),
                    ),
                    filters=(),
                ),
                default=ir.NoDefault(),
                model_name=ir.DefaultModelName(),
                step=ir.CreatingStep.fake(),
            ),
            ir.Field.looked_up(FieldName("department"), department, ir.NoDefault()),
        ),
        filters=(),
    )

    assert relation.lookups() == (mentor, department, company)


def test_a_lifted_field_looks_up_each_entity_on_its_way_outermost_first() -> None:
    mentor = lookup(FieldName("mentor_id"), Employee, Optionality.OPTIONAL)
    department = lookup(FieldName("department_id"), Department)
    company = lookup(FieldName("company_id"), Company)
    relation = ir.Relation(
        from_model=ir.FromModelName("Employee"),
        fields=(
            ir.Field.looked_up(
                FieldName("mentor_company"),
                ir.ChainedLookup(chain=(mentor, department, company)),
                ir.NoDefault(),
            ),
            ir.Field(
                name=FieldName("mentor_department_name"),
                info=FieldInfo.from_annotation(str | None),
                value=ir.Lifted(
                    through=(mentor, department),
                    field=ir.SubjectField(field=FieldName("name")),
                ),
                default=ir.NoDefault(),
            ),
        ),
        filters=(),
    )

    assert relation.lookups() == (mentor, department, company)


def test_a_chain_is_optional_iff_a_lookup_on_its_way_is() -> None:
    mentor = lookup(FieldName("mentor_id"), Employee, Optionality.OPTIONAL)
    department = lookup(FieldName("department_id"), Department)
    company = lookup(FieldName("company_id"), Company)

    assert (
        ir.ChainedLookup(chain=(department, company)).annotation(),
        ir.ChainedLookup(chain=(mentor, department)).annotation(),
    ) == (Company, Department | None)


def test_admitting_none_keeps_the_fields_constraints_inside_the_none() -> None:
    field = own_field(FieldName("name"), Annotated[str, pydantic.Field(min_length=1)])

    widened = field.admitting_none()

    assert (widened.annotation(), widened.info.metadata) == (
        Annotated[str, *field.info.metadata] | None,
        [],
    )
    assert field.info.metadata


def test_a_relation_of_own_fields_has_no_lookups() -> None:
    assert ir.Relation.of(ir.FromModel(from_model=Employee)).lookups() == ()
